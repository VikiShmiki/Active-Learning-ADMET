#!/bin/bash
#SBATCH --job-name=rf_al
#SBATCH --partition=hpc-queue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH --time=1-00:00:00
#SBATCH --nice=50
#SBATCH --requeue
#SBATCH --output=/home/hpc/users/jana.hristova/al2/logs_rf/rf_al_%j.out
#SBATCH --error=/home/hpc/users/jana.hristova/al2/logs_rf/rf_al_%j.err
#
# Random Forest active-learning backend, full grid.
#
# No container and no GPU. scikit-learn forests have no CUDA path, and the only
# reason the project's Singularity image was ever needed here is that rdkit is
# absent from the host Python. The pinned virtualenv at al2/.venv-rf supplies
# it, and matches the image version for version: numpy 1.26.4, pandas 2.1.4,
# scikit-learn 1.7.2, rdkit 2023.09.6. That matters because singularity is NOT
# installed on the hpc-queue compute nodes, only on the login and GPU nodes.
#
# Arm A (primary): all 8 paper endpoints, transform fitted on the full train
#   pool, matching the locked GNN protocol so RF-vs-GNN is interpretable.
# Arm B (sensitivity): transform fitted on the 200 initial labels only. Run
#   only for the 5 endpoints that have a fitted lambda; LogD, KSOL and
#   Caco-2 Papp A->B use the identity transform, for which the fit scope is
#   provably a no-op.
#
# Work is sharded by (endpoint, seed) and fed through xargs -P for load
# balancing, since endpoints differ in size by ~5x. Every shard runs with
# --skip_existing, so the job can be requeued after a failure or timeout and
# will resume rather than recompute.
#
# Each shard is SINGLE-THREADED on purpose. Measured: one trajectory takes the
# same wall time at --n_jobs 1 as at --n_jobs 8, because with 200-680 training
# rows each of the 500 trees is too small to parallelize and joblib spends most
# of its time polling for workers. Throughput therefore comes from running many
# single-threaded shards concurrently, which is both faster per core and a far
# smaller footprint on a shared cluster. BLAS is pinned to one thread so numpy
# cannot oversubscribe behind our back.

set -uo pipefail

AL2=/home/hpc/users/jana.hristova/al2
REPO="${AL2}/Active-Learning-ADMET"
SHARED=/home/hpc/users/viktor.najdovski/manu
PY="${AL2}/.venv-rf/bin/python"
RUNNER="${REPO}/code/classical_baseline/run_rf_active_learning.py"
AGGREGATOR="${REPO}/code/classical_baseline/aggregate_rf_summary.py"
SPLIT_ROOT="${SHARED}/outputs_splits_final"

WORKERS="${WORKERS:-6}"
THREADS="${THREADS:-1}"
SEEDS="${SEEDS:-0,1,2,3,4,5,6,7,8,9}"
SPLIT_MODE="${SPLIT_MODE:-cluster}"
METHODS="${METHODS:-random,epistemic,noiseaware,covdrop,batchbald,badge,coreset,coreset_weighted}"
ARMS="${ARMS:-A B}"

ARM_A_ENDPOINTS=("LogD" "KSOL" "HLM CLint" "MLM CLint" "Caco-2 Papp A->B" \
                 "Caco-2 Permeability Efflux" "MPPB" "MBPB")
# Non-identity transforms only.
ARM_B_ENDPOINTS=("HLM CLint" "MLM CLint" "Caco-2 Permeability Efflux" "MPPB" "MBPB")

mkdir -p "${AL2}/logs_rf"

if [[ ! -x "${PY}" ]]; then
    echo "[rf_al] FATAL: no interpreter at ${PY}" >&2
    exit 2
fi
"${PY}" -c "import numpy,pandas,sklearn,rdkit;from rdkit import Chem" || {
    echo "[rf_al] FATAL: venv is missing a required package" >&2; exit 2; }

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run_shard() {
    local out_root="$1" scope="$2" endpoint="$3" seed="$4"
    "${PY}" "${RUNNER}" \
        --split_root "${SPLIT_ROOT}" \
        --out_root "${AL2}/${out_root}" \
        --split_mode "${SPLIT_MODE}" \
        --endpoints "${endpoint}" \
        --seeds "${seed}" \
        --methods "${METHODS}" \
        --transform_fit_scope "${scope}" \
        --mode paper \
        --n_jobs "${THREADS}" \
        --skip_existing \
        --no_summary
}
export -f run_shard
export PY RUNNER AL2 SPLIT_ROOT SPLIT_MODE METHODS THREADS

build_tasks() {
    local out_root="$1" scope="$2"; shift 2
    local endpoint seed
    for endpoint in "$@"; do
        for seed in ${SEEDS//,/ }; do
            printf '%s\t%s\t%s\t%s\n' "${out_root}" "${scope}" "${endpoint}" "${seed}"
        done
    done
}

TASKFILE="${AL2}/logs_rf/rf_tasks_${SLURM_JOB_ID:-local}.tsv"
: > "${TASKFILE}"
for arm in ${ARMS}; do
    case "${arm}" in
        A) build_tasks out_rf_al train_pool "${ARM_A_ENDPOINTS[@]}" >> "${TASKFILE}" ;;
        B) build_tasks out_rf_al_initlabel initial_labeled "${ARM_B_ENDPOINTS[@]}" >> "${TASKFILE}" ;;
        *) echo "unknown arm: ${arm}" >&2; exit 2 ;;
    esac
done

echo "[rf_al] job=${SLURM_JOB_ID:-local} node=$(hostname) arms='${ARMS}'"
echo "[rf_al] tasks=$(wc -l < "${TASKFILE}") workers=${WORKERS} threads=${THREADS}"
echo "[rf_al] python=$("${PY}" --version 2>&1)"
echo "[rf_al] started $(date -Is)"

# Largest endpoints first so the long tasks start early and pack well.
awk -F'\t' 'BEGIN{OFS="\t"} {
        w["KSOL"]=1; w["LogD"]=2; w["MLM CLint"]=3; w["HLM CLint"]=4;
        w["Caco-2 Permeability Efflux"]=5; w["Caco-2 Papp A->B"]=6;
        w["MPPB"]=7; w["MBPB"]=8;
        print (w[$3]?w[$3]:9), $0
    }' "${TASKFILE}" \
  | sort -n -k1,1 | cut -f2- \
  | xargs -d '\n' -P "${WORKERS}" -I{} bash -c 'IFS=$'"'"'\t'"'"' read -r o s e d <<< "{}"; run_shard "$o" "$s" "$e" "$d"'

status=$?
echo "[rf_al] shards finished (status=${status}) $(date -Is)"

# Rebuild across-seed summaries, which no single shard could compute.
for arm in ${ARMS}; do
    case "${arm}" in
        A) root=out_rf_al ;;
        B) root=out_rf_al_initlabel ;;
    esac
    "${PY}" "${AGGREGATOR}" --out_root "${AL2}/${root}" \
        --split_mode "${SPLIT_MODE}" --expected_seeds 10
done

echo "[rf_al] done $(date -Is)"

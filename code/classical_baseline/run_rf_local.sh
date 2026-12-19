#!/bin/bash
# Run the Random Forest active-learning grid locally, without SLURM or a container.
#
# Why no container: the project image was only ever needed here because rdkit is
# absent from the host Python. The pinned virtualenv at al2/.venv-rf supplies it
# and matches the image version for version (numpy 1.26.4, pandas 2.1.4,
# scikit-learn 1.7.2, rdkit 2023.09.6).
#
# Why not SLURM: singularity is not installed on the hpc-queue compute nodes,
# and those nodes run Python 3.13 while this venv is 3.10 (and python3.13-venv
# is unavailable there), so the queue cannot run this code as-is.
#
# Each shard is single-threaded on purpose: a trajectory takes the same wall
# time at --n_jobs 1 as at --n_jobs 8, because with 200-680 training rows the
# 500 trees are too small to parallelize. Throughput comes from concurrency
# across shards. BLAS is pinned so numpy cannot oversubscribe.
#
# Runs nice'd by default, since a login node is shared. Fully resumable: every
# shard uses --skip_existing, so re-running after an interruption continues
# instead of recomputing.
#
# Usage:
#   ./run_rf_local.sh                      # both arms, 4 workers
#   WORKERS=6 ARMS=A ./run_rf_local.sh     # Arm A only, 6 workers
#   SEEDS=0,1 ./run_rf_local.sh            # a subset of seeds
#
# Detached:
#   nohup ./run_rf_local.sh > ~/al2/logs_rf/local.log 2>&1 &
#
# To stop:  pkill -f run_rf_active_learning.py

set -uo pipefail

AL2=/home/hpc/users/jana.hristova/al2
REPO="${AL2}/Active-Learning-ADMET"
SHARED=/home/hpc/users/viktor.najdovski/manu
PY="${AL2}/.venv-rf/bin/python"
RUNNER="${REPO}/code/classical_baseline/run_rf_active_learning.py"
AGGREGATOR="${REPO}/code/classical_baseline/aggregate_rf_summary.py"
SPLIT_ROOT="${SHARED}/outputs_splits_final"

WORKERS="${WORKERS:-4}"
THREADS="${THREADS:-1}"
NICENESS="${NICENESS:-19}"
SEEDS="${SEEDS:-0,1,2,3,4,5,6,7,8,9}"
SPLIT_MODE="${SPLIT_MODE:-cluster}"
METHODS="${METHODS:-random,epistemic,noiseaware,covdrop,batchbald,badge,coreset,coreset_weighted}"
ARMS="${ARMS:-A B}"

ARM_A_ENDPOINTS=("LogD" "KSOL" "HLM CLint" "MLM CLint" "Caco-2 Papp A->B" \
                 "Caco-2 Permeability Efflux" "MPPB" "MBPB")
# Non-identity transforms only: LogD, KSOL and Caco-2 Papp A->B use the
# identity transform, for which the fit scope is provably a no-op.
ARM_B_ENDPOINTS=("HLM CLint" "MLM CLint" "Caco-2 Permeability Efflux" "MPPB" "MBPB")

mkdir -p "${AL2}/logs_rf"

if [[ ! -x "${PY}" ]]; then
    echo "[rf_al] FATAL: no interpreter at ${PY}" >&2
    exit 2
fi
"${PY}" -c "import numpy,pandas,sklearn,rdkit;from rdkit import Chem" || {
    echo "[rf_al] FATAL: venv is missing a required package" >&2; exit 2; }
if [[ ! -d "${SPLIT_ROOT}" ]]; then
    echo "[rf_al] FATAL: split root not readable: ${SPLIT_ROOT}" >&2
    exit 2
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run_shard() {
    local out_root="$1" scope="$2" endpoint="$3" seed="$4"
    local log="${AL2}/logs_rf/shard_${out_root}_${endpoint// /_}_seed${seed}.log"
    nice -n "${NICENESS}" "${PY}" "${RUNNER}" \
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
        --no_summary \
        > "${log}" 2>&1
    local rc=$?
    if [[ ${rc} -ne 0 ]]; then
        echo "[rf_al] SHARD FAILED rc=${rc}: ${out_root} ${endpoint} seed${seed} (see ${log})" >&2
    else
        echo "[rf_al] done: ${out_root} ${endpoint} seed${seed}"
    fi
    return 0  # keep the pool going; failures are reported and resumable
}
export -f run_shard
export PY RUNNER AL2 SPLIT_ROOT SPLIT_MODE METHODS THREADS NICENESS

build_tasks() {
    local out_root="$1" scope="$2"; shift 2
    local endpoint seed
    for endpoint in "$@"; do
        for seed in ${SEEDS//,/ }; do
            printf '%s\t%s\t%s\t%s\n' "${out_root}" "${scope}" "${endpoint}" "${seed}"
        done
    done
}

TASKFILE="${AL2}/logs_rf/rf_tasks_local_$$.tsv"
: > "${TASKFILE}"
for arm in ${ARMS}; do
    case "${arm}" in
        A) build_tasks out_rf_al train_pool "${ARM_A_ENDPOINTS[@]}" >> "${TASKFILE}" ;;
        B) build_tasks out_rf_al_initlabel initial_labeled "${ARM_B_ENDPOINTS[@]}" >> "${TASKFILE}" ;;
        *) echo "unknown arm: ${arm}" >&2; exit 2 ;;
    esac
done

echo "[rf_al] host=$(hostname) arms='${ARMS}' python=$("${PY}" --version 2>&1)"
echo "[rf_al] tasks=$(wc -l < "${TASKFILE}") workers=${WORKERS} threads=${THREADS} nice=${NICENESS}"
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

echo "[rf_al] shards finished $(date -Is)"

for arm in ${ARMS}; do
    case "${arm}" in
        A) root=out_rf_al ;;
        B) root=out_rf_al_initlabel ;;
    esac
    "${PY}" "${AGGREGATOR}" --out_root "${AL2}/${root}" \
        --split_mode "${SPLIT_MODE}" --expected_seeds 10
done

rm -f "${TASKFILE}"
echo "[rf_al] done $(date -Is)"

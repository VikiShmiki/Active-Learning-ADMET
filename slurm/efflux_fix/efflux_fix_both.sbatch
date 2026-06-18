#!/usr/bin/env bash
#SBATCH --job-name=efflux_fix_both
#SBATCH --partition=openlab-queue
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=18:00:00
#SBATCH --output=/home/hpc/users/viktor.najdovski/manu/logs/efflux_fix/slurm/efflux_fix_%j.out
#SBATCH --error=/home/hpc/users/viktor.najdovski/manu/logs/efflux_fix/slurm/efflux_fix_%j.err

set -euo pipefail

SHARED_ROOT="/home/hpc/users/viktor.najdovski/manu"
REPO="${REPO:-$SHARED_ROOT}"
SIF="$SHARED_ROOT/images/active-learning.sif"
SPLIT_ROOT="$SHARED_ROOT/outputs_splits_final"
DE_OUT_ROOT="$SHARED_ROOT/out_ensemble_efflux_fix"
MC_OUT_ROOT="$SHARED_ROOT/out_mc_dropout_efflux_fix"
LOG_ROOT="$SHARED_ROOT/logs/efflux_fix/run"
HF_TMP="$SHARED_ROOT/logs/efflux_fix/hf_${SLURM_JOB_ID:-manual}"

ENDPOINT="Caco-2 Permeability Efflux"
SEEDS="0,1,2,3,4,5,6,7,8,9"
ACQ_METHODS="random,epistemic,noiseaware,covdrop,batchbald,badge,coreset"
SPLIT_MODE="cluster"
MAX_ROUNDS=10
ENSEMBLE_SIZE=5

mkdir -p "$DE_OUT_ROOT" "$MC_OUT_ROOT" "$LOG_ROOT" "$HF_TMP/de" "$HF_TMP/mc"

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

run_de() {
  CUDA_VISIBLE_DEVICES=0 singularity exec --nv \
    -B "$REPO:/work" \
    -B "$DE_OUT_ROOT:$DE_OUT_ROOT" \
    -B "$SPLIT_ROOT:$SPLIT_ROOT" \
    -B "$HF_TMP:$HF_TMP" \
    "$SIF" \
    env PYTHONNOUSERSITE=1 \
        HF_HOME="$HF_TMP/de" \
        HF_DATASETS_CACHE="$HF_TMP/de/datasets" \
        HF_HUB_CACHE="$HF_TMP/de/hub" \
    python /work/code/ensemble/run_active_learning.py \
      --mode paper \
      --device cuda \
      --seeds "$SEEDS" \
      --endpoints "$ENDPOINT" \
      --split_mode "$SPLIT_MODE" \
      --ensemble_size "$ENSEMBLE_SIZE" \
      --acq_methods "$ACQ_METHODS" \
      --max_rounds "$MAX_ROUNDS" \
      --shortlist_multiplier 10 \
      --split_root "$SPLIT_ROOT" \
      --out_root "$DE_OUT_ROOT" \
      --no_uncert_hist
}

run_mc() {
  CUDA_VISIBLE_DEVICES=1 singularity exec --nv \
    -B "$REPO:/work" \
    -B "$MC_OUT_ROOT:$MC_OUT_ROOT" \
    -B "$SPLIT_ROOT:$SPLIT_ROOT" \
    -B "$HF_TMP:$HF_TMP" \
    "$SIF" \
    env PYTHONNOUSERSITE=1 \
        HF_HOME="$HF_TMP/mc" \
        HF_DATASETS_CACHE="$HF_TMP/mc/datasets" \
        HF_HUB_CACHE="$HF_TMP/mc/hub" \
    python /work/code/mc_dropout/run_active_learning.py \
      --mode paper \
      --device cuda \
      --seeds "$SEEDS" \
      --endpoints "$ENDPOINT" \
      --split_mode "$SPLIT_MODE" \
      --acq_methods "$ACQ_METHODS" \
      --max_rounds "$MAX_ROUNDS" \
      --shortlist_multiplier 10 \
      --split_root "$SPLIT_ROOT" \
      --out_root "$MC_OUT_ROOT" \
      --no_uncert_hist
}

echo "[$(date -Is)] Starting Efflux fix job ${SLURM_JOB_ID:-manual}"
echo "Deep Ensemble output: $DE_OUT_ROOT"
echo "MC-Dropout output:    $MC_OUT_ROOT"

set +e
run_de > "$LOG_ROOT/de_${SLURM_JOB_ID:-manual}.log" 2>&1 &
DE_PID=$!
run_mc > "$LOG_ROOT/mc_${SLURM_JOB_ID:-manual}.log" 2>&1 &
MC_PID=$!

wait "$DE_PID"
DE_STATUS=$?
wait "$MC_PID"
MC_STATUS=$?
set -e

echo "[$(date -Is)] Deep Ensemble status: $DE_STATUS"
echo "[$(date -Is)] MC-Dropout status: $MC_STATUS"

if [[ "$DE_STATUS" -ne 0 || "$MC_STATUS" -ne 0 ]]; then
  echo "Efflux fix failed; see $LOG_ROOT/de_${SLURM_JOB_ID:-manual}.log and $LOG_ROOT/mc_${SLURM_JOB_ID:-manual}.log" >&2
  exit 1
fi

echo "[$(date -Is)] Efflux fix complete"

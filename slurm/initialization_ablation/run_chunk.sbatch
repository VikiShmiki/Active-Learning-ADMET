#!/usr/bin/env bash
#SBATCH --job-name=task9_init
#SBATCH --account=cybermacs-users
#SBATCH --partition=openlab-queue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/home/hpc/users/viktor.najdovski/manu/logs/initialization_ablation/slurm/%x_%A_%a.out
#SBATCH --error=/home/hpc/users/viktor.najdovski/manu/logs/initialization_ablation/slurm/%x_%A_%a.err

set -euo pipefail

: "${TASK9_REGIME:?export TASK9_REGIME=uniform_random or ecfp_kcenter}"
: "${TASK9_BACKEND:?export TASK9_BACKEND=mc_dropout or deep_ensemble}"
: "${SLURM_ARRAY_TASK_ID:?submit as --array=0-29%1}"

# One array task runs one seed/endpoint cell. This keeps every invocation well
# below the cluster's 24-hour wall-time cap. The %1 array throttle enforces the
# account's one-active-job rule.
TASK9_SEED=$((SLURM_ARRAY_TASK_ID / 3))
case $((SLURM_ARRAY_TASK_ID % 3)) in
  0) TASK9_ENDPOINT="KSOL"; TASK9_ENDPOINT_SLUG="ksol" ;;
  1) TASK9_ENDPOINT="HLM CLint"; TASK9_ENDPOINT_SLUG="hlm_clint" ;;
  2) TASK9_ENDPOINT="Caco-2 Permeability Efflux"; TASK9_ENDPOINT_SLUG="efflux" ;;
esac
TASK9_CELL="seed${TASK9_SEED}/${TASK9_ENDPOINT_SLUG}"

ROOT=/home/hpc/users/viktor.najdovski/manu
SIF="$ROOT/images/active-learning.sif"
SPLIT_ROOT="$ROOT/outputs_splits_initialization_ablation/$TASK9_REGIME"
OUT_ROOT="$ROOT/out_initialization_ablation/$TASK9_REGIME/$TASK9_BACKEND/$TASK9_CELL"
LOG_ROOT="$ROOT/logs/initialization_ablation/$TASK9_REGIME/$TASK9_BACKEND/$TASK9_CELL"
METHODS="random,epistemic,coreset"

case "$TASK9_BACKEND" in
  mc_dropout)
    SCRIPT=/work/code/mc_dropout/run_active_learning.py
    EXTRA_ARGS=()
    ;;
  deep_ensemble)
    SCRIPT=/work/code/ensemble/run_active_learning.py
    EXTRA_ARGS=(--ensemble_size 5)
    ;;
  *)
    echo "Unknown TASK9_BACKEND=$TASK9_BACKEND" >&2
    exit 2
    ;;
esac

if [[ -e "$OUT_ROOT" ]] && find "$OUT_ROOT" -mindepth 1 -print -quit | grep -q .; then
  echo "Refusing non-empty output root: $OUT_ROOT" >&2
  exit 3
fi
mkdir -p "$OUT_ROOT" "$LOG_ROOT/hf" "$ROOT/logs/initialization_ablation/slurm"

{
  echo "[$(date -Is)] Task 9 start job=${SLURM_JOB_ID:-unknown} array_task=$SLURM_ARRAY_TASK_ID"
  echo "regime=$TASK9_REGIME backend=$TASK9_BACKEND seed=$TASK9_SEED endpoint=$TASK9_ENDPOINT cell=$TASK9_CELL"
  echo "split_root=$SPLIT_ROOT"
  echo "out_root=$OUT_ROOT"
  nvidia-smi || true

  singularity exec --nv \
    -B "$ROOT:/work" \
    -B "$LOG_ROOT/hf:$LOG_ROOT/hf" \
    "$SIF" \
    env PYTHONNOUSERSITE=1 \
        HF_HOME="$LOG_ROOT/hf" \
        HF_DATASETS_CACHE="$LOG_ROOT/hf/datasets" \
        HF_HUB_CACHE="$LOG_ROOT/hf/hub" \
    python "$SCRIPT" \
      --mode paper \
      --device cuda \
      --seeds "$TASK9_SEED" \
      --endpoints "$TASK9_ENDPOINT" \
      --split_mode cluster \
      --acq_methods "$METHODS" \
      --max_rounds 10 \
      --shortlist_multiplier 10 \
      --split_root "$SPLIT_ROOT" \
      --out_root "$OUT_ROOT" \
      --no_uncert_hist \
      "${EXTRA_ARGS[@]}"

  echo "[$(date -Is)] Task 9 complete job=${SLURM_JOB_ID:-unknown}"
} 2>&1 | tee "$LOG_ROOT/run_${SLURM_JOB_ID:-manual}.log"

#!/usr/bin/env bash
#SBATCH --job-name=shift_gradient
#SBATCH --account=cybermacs-users
#SBATCH --partition=openlab-queue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/home/hpc/users/viktor.najdovski/manu/logs/similarity/slurm/%x_%A_%a.out
#SBATCH --error=/home/hpc/users/viktor.najdovski/manu/logs/similarity/slurm/%x_%A_%a.err

set -euo pipefail

# Submit an explicit range sized to the site's current array limit.
: "${SLURM_ARRAY_TASK_ID:?submit with --array START-END%1}"
if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID > 179 )); then
  echo "Array task must be between 0 and 179" >&2
  exit 2
fi

# For each backend: three split modes x ten seeds x three endpoints.
TASK10_BACKEND_ID=$((SLURM_ARRAY_TASK_ID / 90))
TASK10_CELL_ID=$((SLURM_ARRAY_TASK_ID % 90))
TASK10_MODE_ID=$((TASK10_CELL_ID / 30))
TASK10_SEED=$(((TASK10_CELL_ID % 30) / 3))
TASK10_ENDPOINT_ID=$((TASK10_CELL_ID % 3))
case $TASK10_BACKEND_ID in
  0) TASK10_BACKEND=mc_dropout; SCRIPT=/work/code/mc_dropout/run_active_learning.py; EXTRA_ARGS=() ;;
  1) TASK10_BACKEND=deep_ensemble; SCRIPT=/work/code/ensemble/run_active_learning.py; EXTRA_ARGS=(--ensemble_size 5) ;;
esac
case $TASK10_MODE_ID in
  0) TASK10_MODE=random ;;
  1) TASK10_MODE=scaffold ;;
  2) TASK10_MODE=cluster ;;
esac
case $TASK10_ENDPOINT_ID in
  0) TASK10_ENDPOINT=KSOL; TASK10_SLUG=ksol ;;
  1) TASK10_ENDPOINT='HLM CLint'; TASK10_SLUG=hlm_clint ;;
  2) TASK10_ENDPOINT='Caco-2 Permeability Efflux'; TASK10_SLUG=efflux ;;
esac

ROOT=/home/hpc/users/viktor.najdovski/manu
SPLIT_ROOT="$ROOT/outputs_splits_similarity"
OUT_ROOT="$ROOT/out_similarity/$TASK10_MODE/$TASK10_BACKEND/seed$TASK10_SEED/$TASK10_SLUG"
LOG_ROOT="$ROOT/logs/similarity/$TASK10_MODE/$TASK10_BACKEND/seed$TASK10_SEED/$TASK10_SLUG"
SIF="$ROOT/images/active-learning.sif"

if [[ -e "$OUT_ROOT" ]] && find "$OUT_ROOT" -mindepth 1 -print -quit | grep -q .; then
  echo "Refusing nonempty output root: $OUT_ROOT" >&2
  exit 3
fi
mkdir -p "$OUT_ROOT" "$LOG_ROOT/hf" "$ROOT/logs/similarity/slurm"

echo "[$(date -Is)] split=$TASK10_MODE backend=$TASK10_BACKEND seed=$TASK10_SEED endpoint=$TASK10_ENDPOINT"
singularity exec --nv \
  -B "$ROOT:/work" \
  "$SIF" \
  env PYTHONNOUSERSITE=1 \
      HF_HOME="$LOG_ROOT/hf" \
      HF_DATASETS_CACHE="$LOG_ROOT/hf/datasets" \
      HF_HUB_CACHE="$LOG_ROOT/hf/hub" \
  python "$SCRIPT" \
    --mode paper \
    --device cuda \
    --seeds "$TASK10_SEED" \
    --endpoints "$TASK10_ENDPOINT" \
    --split_mode "$TASK10_MODE" \
    --transform_fit_scope initial_labeled \
    --split_root "$SPLIT_ROOT" \
    --out_root "$OUT_ROOT" \
    --acq_methods random,epistemic,coreset \
    --max_rounds 10 \
    --shortlist_multiplier 10 \
    --no_uncert_hist \
    "${EXTRA_ARGS[@]}"
echo "[$(date -Is)] completed"

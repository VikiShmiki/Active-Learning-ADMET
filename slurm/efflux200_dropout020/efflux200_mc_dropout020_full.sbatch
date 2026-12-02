#!/usr/bin/env bash
#SBATCH --job-name=efflux200_mc_d020
#SBATCH --account=cybermacs-users
#SBATCH --partition=openlab-queue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/home/hpc/users/viktor.najdovski/manu/logs/efflux200_dropout020/slurm/efflux200_mc_d020_%j.out
#SBATCH --error=/home/hpc/users/viktor.najdovski/manu/logs/efflux200_dropout020/slurm/efflux200_mc_d020_%j.err

# MC-Dropout-only correction for Caco-2 Permeability Efflux. The prior
# Efflux-200 MC run used dropout=0.25; this run uses the standard dropout=0.20
# used by every other paper endpoint. The already-matched Deep Ensemble run is
# intentionally reused and is not rerun here.

set -eu

ROOT=/home/hpc/users/viktor.najdovski/manu
SIF="$ROOT/images/active-learning.sif"
SPLIT_ROOT="$ROOT/outputs_splits_final"
OUT_ROOT="$ROOT/out_mc_dropout_efflux200_dropout020"
LOG_ROOT="$ROOT/logs/efflux200_dropout020"
ACQ_METHODS="random,epistemic,noiseaware,covdrop,batchbald,badge,coreset"
SEEDS="0,1,2,3,4,5,6,7,8,9"
ENDPOINT="Caco-2 Permeability Efflux"

mkdir -p "$OUT_ROOT" "$LOG_ROOT/slurm" "$LOG_ROOT/hf_mc"

echo "[$(date -Is)] Starting Efflux-200 MC-Dropout dropout=0.20 rerun job ${SLURM_JOB_ID:-unknown}"
echo "MC-Dropout output: $OUT_ROOT"

singularity exec --nv \
  -B "$ROOT:/work" \
  -B "$LOG_ROOT/hf_mc:$LOG_ROOT/hf_mc" \
  "$SIF" \
  env PYTHONNOUSERSITE=1 \
      HF_HOME="$LOG_ROOT/hf_mc" \
      HF_DATASETS_CACHE="$LOG_ROOT/hf_mc/datasets" \
      HF_HUB_CACHE="$LOG_ROOT/hf_mc/hub" \
  python /work/code/mc_dropout/run_active_learning.py \
    --mode paper --device cuda \
    --seeds "$SEEDS" \
    --endpoints "$ENDPOINT" \
    --split_mode cluster \
    --acq_methods "$ACQ_METHODS" \
    --max_rounds 10 \
    --shortlist_multiplier 10 \
    --split_root "$SPLIT_ROOT" \
    --out_root "$OUT_ROOT" \
    --no_uncert_hist \
  > "$LOG_ROOT/mc_${SLURM_JOB_ID:-run}.log" 2>&1

echo "[$(date -Is)] Efflux-200 MC-Dropout dropout=0.20 rerun complete"

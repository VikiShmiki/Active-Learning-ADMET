#!/usr/bin/env bash
#SBATCH --job-name=efflux200
#SBATCH --account=cybermacs-users
#SBATCH --partition=openlab-queue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/home/hpc/users/viktor.najdovski/manu/logs/efflux200/slurm/efflux200_%j.out
#SBATCH --error=/home/hpc/users/viktor.najdovski/manu/logs/efflux200/slurm/efflux200_%j.err

# Full protocol-matched Efflux rerun at initial_labeled_size=200 (was 100).
# Mirrors the earlier efflux_fix job structure: MC-Dropout and Deep Ensemble
# run concurrently, sharing one GPU (this node's gres=gpu:2 allocations hit a
# broken MIG instance during validation; gres=gpu:1 shared by both backends
# was confirmed reliable in the pre-submit smoke test).
#
# Endpoint scope: Caco-2 Permeability Efflux only. Seeds 0-9, all 7 methods,
# 10 rounds, both backends. Output roots are new (efflux200), not the final
# roots -- they are meant to supersede the current "efflux_fix" (100-initial)
# roots referenced in STATUS.md after validation passes.

set -eu

ROOT=/home/hpc/users/viktor.najdovski/manu
SIF="$ROOT/images/active-learning.sif"
SPLIT_ROOT="$ROOT/outputs_splits_final"
MC_OUT_ROOT="$ROOT/out_mc_dropout_efflux200"
DE_OUT_ROOT="$ROOT/out_ensemble_efflux200"
LOG_ROOT="$ROOT/logs/efflux200"
ACQ_METHODS="random,epistemic,noiseaware,covdrop,batchbald,badge,coreset"
SEEDS="0,1,2,3,4,5,6,7,8,9"
ENDPOINT="Caco-2 Permeability Efflux"

mkdir -p "$MC_OUT_ROOT" "$DE_OUT_ROOT" "$LOG_ROOT/slurm" "$LOG_ROOT/hf_mc" "$LOG_ROOT/hf_de"

echo "[$(date -Is)] Starting Efflux-200 full run job ${SLURM_JOB_ID:-unknown}"
echo "MC-Dropout output:  $MC_OUT_ROOT"
echo "Deep Ensemble output: $DE_OUT_ROOT"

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
    --out_root "$MC_OUT_ROOT" \
    --no_uncert_hist \
  > "$LOG_ROOT/mc_${SLURM_JOB_ID:-run}.log" 2>&1 &
MC_PID=$!

singularity exec --nv \
  -B "$ROOT:/work" \
  -B "$LOG_ROOT/hf_de:$LOG_ROOT/hf_de" \
  "$SIF" \
  env PYTHONNOUSERSITE=1 \
      HF_HOME="$LOG_ROOT/hf_de" \
      HF_DATASETS_CACHE="$LOG_ROOT/hf_de/datasets" \
      HF_HUB_CACHE="$LOG_ROOT/hf_de/hub" \
  python /work/code/ensemble/run_active_learning.py \
    --mode paper --device cuda \
    --seeds "$SEEDS" \
    --endpoints "$ENDPOINT" \
    --split_mode cluster \
    --acq_methods "$ACQ_METHODS" \
    --ensemble_size 5 \
    --max_rounds 10 \
    --shortlist_multiplier 10 \
    --split_root "$SPLIT_ROOT" \
    --out_root "$DE_OUT_ROOT" \
    --no_uncert_hist \
  > "$LOG_ROOT/de_${SLURM_JOB_ID:-run}.log" 2>&1 &
DE_PID=$!

wait "$MC_PID"; MC_STATUS=$?
wait "$DE_PID"; DE_STATUS=$?

echo "[$(date -Is)] MC-Dropout status: $MC_STATUS"
echo "[$(date -Is)] Deep Ensemble status: $DE_STATUS"
echo "[$(date -Is)] Efflux-200 full run complete"

exit $(( MC_STATUS || DE_STATUS ))

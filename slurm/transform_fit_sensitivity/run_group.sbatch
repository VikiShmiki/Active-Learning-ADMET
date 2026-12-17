#!/usr/bin/env bash
#SBATCH --job-name=transform_fit_sensitivity
#SBATCH --account=cybermacs-users
#SBATCH --partition=openlab-queue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-4%1
#SBATCH --output=/home/hpc/users/viktor.najdovski/manu/logs/transform_fit_sensitivity/slurm/%x_%A_%a.out
#SBATCH --error=/home/hpc/users/viktor.najdovski/manu/logs/transform_fit_sensitivity/slurm/%x_%A_%a.err

set -euo pipefail

: "${SLURM_ARRAY_TASK_ID:?submit as a five-task array}"
TFS_GROUP=$SLURM_ARRAY_TASK_ID
if (( TFS_GROUP < 0 || TFS_GROUP > 4 )); then
  echo "Array task must be in 0..4" >&2
  exit 2
fi

TFS_ROOT=/home/hpc/users/viktor.najdovski/manu
TFS_SIF="$TFS_ROOT/images/active-learning.sif"
TFS_SPLITS="$TFS_ROOT/outputs_splits_final"
for TFS_SEED in $((2 * TFS_GROUP)) $((2 * TFS_GROUP + 1)); do
  for TFS_BACKEND in mc_dropout deep_ensemble; do
    case "$TFS_BACKEND" in
      mc_dropout)
        TFS_SCRIPT=/work/code/mc_dropout/run_active_learning.py
        TFS_EXTRA=()
        ;;
      deep_ensemble)
        TFS_SCRIPT=/work/code/ensemble/run_active_learning.py
        TFS_EXTRA=(--ensemble_size 5)
        ;;
    esac
    for TFS_SLUG in hlm_clint efflux; do
      case "$TFS_SLUG" in
        hlm_clint) TFS_ENDPOINT='HLM CLint' ;;
        efflux) TFS_ENDPOINT='Caco-2 Permeability Efflux' ;;
      esac
      TFS_OUT="$TFS_ROOT/out_transform_fit_sensitivity/target_stratified_initial_fit/$TFS_BACKEND/seed$TFS_SEED/$TFS_SLUG"
      TFS_LOG="$TFS_ROOT/logs/transform_fit_sensitivity/$TFS_BACKEND/seed$TFS_SEED/$TFS_SLUG"
      if [[ -e "$TFS_OUT" ]] && find "$TFS_OUT" -mindepth 1 -print -quit | grep -q .; then
        echo "Refusing nonempty output root: $TFS_OUT" >&2
        exit 3
      fi
      mkdir -p "$TFS_OUT" "$TFS_LOG/hf"
      echo "[$(date -Is)] group=$TFS_GROUP seed=$TFS_SEED backend=$TFS_BACKEND endpoint=$TFS_ENDPOINT"
      singularity exec --nv -B "$TFS_ROOT:/work" "$TFS_SIF" \
        env PYTHONNOUSERSITE=1 \
            HF_HOME="$TFS_LOG/hf" \
            HF_DATASETS_CACHE="$TFS_LOG/hf/datasets" \
            HF_HUB_CACHE="$TFS_LOG/hf/hub" \
        python "$TFS_SCRIPT" \
          --mode paper --device cuda \
          --seeds "$TFS_SEED" \
          --endpoints "$TFS_ENDPOINT" \
          --split_mode cluster \
          --transform_fit_scope initial_labeled \
          --split_root "$TFS_SPLITS" \
          --out_root "$TFS_OUT" \
          --acq_methods random,epistemic,coreset \
          --max_rounds 10 \
          --shortlist_multiplier 10 \
          --no_uncert_hist \
          "${TFS_EXTRA[@]}"
      echo "[$(date -Is)] completed seed=$TFS_SEED backend=$TFS_BACKEND endpoint=$TFS_ENDPOINT"
    done
  done
done
echo "[$(date -Is)] completed group=$TFS_GROUP"

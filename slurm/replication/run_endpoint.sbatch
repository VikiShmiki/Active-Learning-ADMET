#!/usr/bin/env bash
#SBATCH --job-name=admet_replication
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/replication/%x_%j.out
#SBATCH --error=logs/replication/%x_%j.err

set -euo pipefail

: "\${ADMET_SIF:?Set ADMET_SIF to the readable project container}"
if (( $# != 5 )); then
    echo 'Usage: run_endpoint.sbatch {mc_dropout|deep_ensemble} SPLIT_ROOT ENDPOINT SEEDS OUT_ROOT' >&2
    exit 2
fi
backend=$1
split_root=$2
endpoint=$3
seeds=$4
out=$5
case "$backend" in
    mc_dropout) runner=code/mc_dropout/run_active_learning.py; extra=() ;;
    deep_ensemble) runner=code/ensemble/run_active_learning.py; extra=(--ensemble_size 5) ;;
    *) echo "Unknown backend: $backend" >&2; exit 2 ;;
esac
if [[ -e "$out" ]]; then
    echo "Choose a fresh output root: $out" >&2
    exit 3
fi
singularity exec --nv -B "$PWD:/work" "$ADMET_SIF" env PYTHONNOUSERSITE=1 \
    python "$runner" --device cuda --split_root "$split_root" --endpoints "$endpoint" \
    --seeds "$seeds" --out_root "$out" --split_mode "\${ADMET_SPLIT_MODE:-cluster}" \
    --mode "\${ADMET_MODE:-paper}" --max_rounds "\${ADMET_ROUNDS:-10}" \
    --acq_methods "\${ADMET_METHODS:-random,epistemic,coreset}" \
    --transform_fit_scope initial_labeled --prospective_targets --no_uncert_hist "\${extra[@]}"

#!/usr/bin/env bash
#SBATCH --job-name=gnn_architecture
#SBATCH --account=cybermacs-users
#SBATCH --partition=openlab-queue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-4%1
#SBATCH --output=logs/architecture_ablation/%x_%A_%a.out

set -euo pipefail

root="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
seed="${SLURM_ARRAY_TASK_ID:?Submit as a seed array}"
for endpoint in KSOL 'HLM CLint'; do
    for variant in fusion graph fingerprint descriptors single_head; do
        cell="$root/out_architecture_ablation/seed$seed/$endpoint/$variant"
        if [[ -e "$cell" ]]; then
            echo "Output root already exists: $cell" >&2
            exit 3
        fi
        mkdir -p "$cell"
        echo "[$(date -Is)] seed=$seed endpoint=$endpoint variant=$variant"
        singularity exec --nv -B "$root:/work" "$root/images/active-learning.sif" \
            env PYTHONNOUSERSITE=1 python /work/code/mc_dropout/run_active_learning.py \
            --split_root /work/outputs_splits_similarity --split_mode cluster \
            --transform_fit_scope initial_labeled --out_root "$cell" \
            --endpoints "$endpoint" --seeds "$seed" --ablation_variant "$variant" \
            --acq_methods random,epistemic --mode paper --device cuda \
            --max_rounds 10 --no_uncert_hist
    done
done

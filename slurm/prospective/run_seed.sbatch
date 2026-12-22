#!/usr/bin/env bash
#SBATCH --job-name=admet_prospective
#SBATCH --account=cybermacs-users
#SBATCH --partition=openlab-queue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=20:00:00
#SBATCH --output=logs/prospective/slurm/%x_%A_%a.out
#SBATCH --error=logs/prospective/slurm/%x_%A_%a.err

set -euo pipefail

: "\${SLURM_ARRAY_TASK_ID:?Submit as tasks 0 through 19}"
if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= 20 )); then
    exit 2
fi

root=$(pwd)
seed=$((SLURM_ARRAY_TASK_ID % 10))
if (( SLURM_ARRAY_TASK_ID < 10 )); then
    backend=mc_dropout
    runner=code/mc_dropout/run_active_learning.py
    extra=()
else
    backend=deep_ensemble
    runner=code/ensemble/run_active_learning.py
    extra=(--ensemble_size 5)
fi

endpoints=(LogD KSOL 'HLM CLint' 'MLM CLint' 'Caco-2 Papp A->B'
           'Caco-2 Permeability Efflux' MPPB MBPB)
splits=outputs_splits_prospective/uniform_random
out="out_prospective/$backend/seed$seed"
mkdir -p "$out" logs/prospective/hf
container=(singularity exec --nv -B "$root:/work"
           "$root/images/active-learning.sif" env PYTHONNOUSERSITE=1
           HF_HOME="$root/logs/prospective/hf" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
           MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1)

for endpoint in "\${endpoints[@]}"; do
    destination="$out/$endpoint"
    if [[ -f "$destination/validated.json" ]]; then
        echo "Skipping validated $backend seed=$seed endpoint=$endpoint"
        continue
    fi
    if [[ -e "$destination" ]]; then
        echo "Unexpected unpublished output: $destination" >&2
        exit 3
    fi
    temporary=$(mktemp -d "$out/.partial-\${SLURM_JOB_ID}.XXXXXX")
    printf '[%s] %s seed=%s endpoint=%s output=%s\n' "$(date -Is)" "$backend" "$seed" "$endpoint" "$temporary"
    "\${container[@]}" python "$runner" --mode paper --device cuda \
        --split_mode cluster --split_root "$splits" --out_root "$temporary" \
        --seeds "$seed" --endpoints "$endpoint" --transform_fit_scope initial_labeled \
        --prospective_targets --no_uncert_hist "\${extra[@]}"
    "\${container[@]}" python code/shared/prospective_analysis.py validate-cell \
        --cell "$temporary" --split-root "$splits" --seed "$seed" --endpoint "$endpoint" --backend "$backend"
    mv -T -- "$temporary" "$destination"
done

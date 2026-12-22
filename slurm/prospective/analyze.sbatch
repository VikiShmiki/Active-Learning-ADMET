#!/usr/bin/env bash
#SBATCH --job-name=admet_prospective_analysis
#SBATCH --account=cybermacs-users
#SBATCH --partition=openlab-queue
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/prospective/slurm/%x_%j.out
#SBATCH --error=logs/prospective/slurm/%x_%j.err

set -euo pipefail
singularity exec -B "$PWD:/work" images/active-learning.sif \
    env PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 \
    python code/shared/prospective_analysis.py compare

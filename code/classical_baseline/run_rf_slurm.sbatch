#!/usr/bin/env bash
#SBATCH --job-name=rf_al
#SBATCH --partition=hpc-queue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH --time=1-00:00:00
#SBATCH --nice=50
#SBATCH --requeue
#SBATCH --output=rf_al_%j.out

set -euo pipefail

# Submit from the repository root, or set RF_REPO to the checkout path.
repo="${RF_REPO:-${SLURM_SUBMIT_DIR:?Submit from the repository root or set RF_REPO}}"
exec bash "$repo/code/classical_baseline/run_rf_local.sh"

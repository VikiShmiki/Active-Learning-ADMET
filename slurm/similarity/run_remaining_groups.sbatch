#!/usr/bin/env bash
#SBATCH --job-name=shift_recovery
#SBATCH --account=cybermacs-users
#SBATCH --partition=cybermacs-queue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --array=0-4%1
#SBATCH --output=/home/hpc/users/viktor.najdovski/manu/logs/similarity/slurm/%x_%A_%a.out
#SBATCH --error=/home/hpc/users/viktor.najdovski/manu/logs/similarity/slurm/%x_%A_%a.err

# Run the 34 remaining cells as five sequential groups. The site now limits
# submitted arrays to five tasks and cybermacs-queue jobs to four hours each.
# Each group has six or seven cells; observed corresponding Deep-Ensemble cells
# took 20-38 minutes each, leaving time margin for cluster-mode variation.
set -euo pipefail

: "${SLURM_ARRAY_TASK_ID:?submit as an array}"
TASK10_STARTS=(146 153 160 167 174)
TASK10_ENDS=(152 159 166 173 179)
TASK10_GROUP=$SLURM_ARRAY_TASK_ID
if (( TASK10_GROUP < 0 || TASK10_GROUP >= ${#TASK10_STARTS[@]} )); then
  echo "Recovery group must be between 0 and 4" >&2
  exit 2
fi

TASK10_ROOT=/home/hpc/users/viktor.najdovski/manu
for (( TASK10_CELL=TASK10_STARTS[TASK10_GROUP]; TASK10_CELL<=TASK10_ENDS[TASK10_GROUP]; TASK10_CELL++ )); do
  echo "[$(date -Is)] recovery_group=$TASK10_GROUP cell=$TASK10_CELL"
  SLURM_ARRAY_TASK_ID=$TASK10_CELL bash "$TASK10_ROOT/slurm/similarity/run_cell.sbatch"
done
echo "[$(date -Is)] recovery_group=$TASK10_GROUP completed"

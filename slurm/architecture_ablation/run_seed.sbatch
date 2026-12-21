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

cell_finished() {
    python3 - "$1" "$seed" "$2" "$3" <<'PY'
import csv
import json
import sys
from pathlib import Path

cell, seed, endpoint, variant = sys.argv[1:]
cell = Path(cell)
key = Path("cluster") / f"seed{seed}" / endpoint
try:
    for method in ("random", "epistemic"):
        with (cell / "outputs" / key / method / "metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        rounds = [(int(row["round"]), int(row["labeled"])) for row in rows]
        if rounds != [(r, 200 + 48 * r) for r in range(11)]:
            sys.exit(1)
        meta = json.loads((cell / "metadata" / key / method / "round10_run_meta.json").read_text())
        if (meta["architecture_variant"], meta["transform_fit_scope"]) != (variant, "initial_labeled"):
            sys.exit(1)
except (OSError, ValueError, KeyError):
    sys.exit(1)
PY
}

for endpoint in KSOL 'HLM CLint'; do
    for variant in fusion graph fingerprint descriptors single_head; do
        cell="$root/out_architecture_ablation/seed$seed/$endpoint/$variant"
        if [[ -e "$cell" ]]; then
            if [[ "${ARCH_RESUME:-0}" != 1 ]]; then
                echo "Output root already exists: $cell" >&2
                exit 3
            fi
            if cell_finished "$cell" "$endpoint" "$variant"; then
                echo "[$(date -Is)] preserving completed cell: $cell"
                continue
            fi
            archive="$root/out_architecture_ablation_interrupted/seed$seed/$endpoint"
            mkdir -p "$archive"
            saved="$(mktemp -d "$archive/$variant.XXXXXX")"
            mv -- "$cell" "$saved/"
            echo "[$(date -Is)] preserved interrupted cell at $saved/$variant"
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

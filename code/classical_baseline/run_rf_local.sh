#!/usr/bin/env bash
# Run the RF grid locally or inside an allocated SLURM job.
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
RF_RUN_ROOT="${RF_RUN_ROOT:-$REPO}"
RF_PYTHON="${RF_PYTHON:-python3}"
SPLIT_ROOT="${SPLIT_ROOT:-$REPO/outputs_splits_final}"
SPLIT_MODE="${SPLIT_MODE:-cluster}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-4}}"
THREADS="${THREADS:-1}"
NICENESS="${NICENESS:-19}"
METHODS="${METHODS:-random,epistemic,noiseaware,covdrop,batchbald,badge,coreset,coreset_weighted}"
RUNNER="$REPO/code/classical_baseline/run_rf_active_learning.py"
AGGREGATOR="$REPO/code/classical_baseline/aggregate_rf_summary.py"

IFS=, read -r -a seeds <<< "${SEEDS:-0,1,2,3,4,5,6,7,8,9}"
read -r -a arms <<< "${ARMS:-A B}"
EXPECTED_SEEDS="${EXPECTED_SEEDS:-${#seeds[@]}}"

# Start the larger pools first. Arm B covers the five fitted transforms.
arm_a=("KSOL" "LogD" "MLM CLint" "HLM CLint" "Caco-2 Permeability Efflux" "Caco-2 Papp A->B" "MPPB" "MBPB")
arm_b=("MLM CLint" "HLM CLint" "Caco-2 Permeability Efflux" "MPPB" "MBPB")

if [[ ! -d "$SPLIT_ROOT/$SPLIT_MODE" ]]; then
    echo "[rf_al] Split directory missing: $SPLIT_ROOT/$SPLIT_MODE" >&2
    exit 2
fi
"$RF_PYTHON" -c 'import numpy, pandas, sklearn; from rdkit import Chem'

mkdir -p "$RF_RUN_ROOT/logs_rf"
task_file="$(mktemp "$RF_RUN_ROOT/logs_rf/tasks.XXXXXX")"
trap 'rm -f -- "$task_file"' EXIT

roots=()
for arm in "${arms[@]}"; do
    case "$arm" in
        A) root=out_rf_al; scope=train_pool; endpoints=("${arm_a[@]}") ;;
        B) root=out_rf_al_initlabel; scope=initial_labeled; endpoints=("${arm_b[@]}") ;;
        *) echo "[rf_al] Unknown arm: $arm" >&2; exit 2 ;;
    esac
    roots+=("$root")
    for endpoint in "${endpoints[@]}"; do
        for seed in "${seeds[@]}"; do
            printf '%s\0' "$root" "$scope" "$endpoint" "$seed" >> "$task_file"
        done
    done
done

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RF_RUN_ROOT RF_PYTHON SPLIT_ROOT SPLIT_MODE THREADS NICENESS METHODS RUNNER

run_shard() {
    local root="$1" scope="$2" endpoint="$3" seed="$4"
    local log="$RF_RUN_ROOT/logs_rf/shard_${root}_${endpoint// /_}_seed${seed}.log"
    if nice -n "$NICENESS" "$RF_PYTHON" "$RUNNER" \
        --split_root "$SPLIT_ROOT" --split_mode "$SPLIT_MODE" \
        --out_root "$RF_RUN_ROOT/$root" --transform_fit_scope "$scope" \
        --endpoints "$endpoint" --seeds "$seed" --methods "$METHODS" \
        --mode paper --n_jobs "$THREADS" --skip_existing --no_summary \
        >"$log" 2>&1; then
        echo "[rf_al] Done: $root $endpoint seed $seed"
    else
        echo "[rf_al] Failed: $root $endpoint seed $seed. See $log" >&2
        return 1
    fi
}
export -f run_shard

xargs -0 -r -n 4 -P "$WORKERS" bash -c 'run_shard "$@"' _ < "$task_file"

for root in "${roots[@]}"; do
    "$RF_PYTHON" "$AGGREGATOR" --out_root "$RF_RUN_ROOT/$root" \
        --split_mode "$SPLIT_MODE" --expected_seeds "$EXPECTED_SEEDS"
done

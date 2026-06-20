#!/usr/bin/env bash
# Sourceable SLURM helpers for the final protocol-matched ADMET benchmark.
#
# This file defines commands; it does not submit anything when sourced or run.
# Configure paths with environment variables before sourcing when needed:
#
#   REPO=/path/to/manu SHARED_ROOT=/shared/project source code/run_final_commands.sh
#   submit_final_chunk 0
#
# Optional mail notifications:
#
#   MAIL_USER=name@example.edu MAIL_TYPE=FAIL,END source code/run_final_commands.sh

REPO="${REPO:-$HOME/manu}"
SHARED_ROOT="${SHARED_ROOT:-/home/hpc/users/viktor.najdovski/manu}"
SIF="${SIF:-$SHARED_ROOT/images/active-learning.sif}"
SPLIT_ROOT="${SPLIT_ROOT:-$SHARED_ROOT/outputs_splits_final}"
DE_OUT_ROOT="${DE_OUT_ROOT:-$SHARED_ROOT/out_ensemble_final}"
MC_OUT_ROOT="${MC_OUT_ROOT:-$SHARED_ROOT/out_mc_dropout_final}"

SPLIT_MODE="${SPLIT_MODE:-cluster}"
ACQ_METHODS="${ACQ_METHODS:-random,epistemic,noiseaware,covdrop,batchbald,badge,coreset}"
ENSEMBLE_SIZE="${ENSEMBLE_SIZE:-5}"
MAX_ROUNDS="${MAX_ROUNDS:-10}"
SHORTLIST_MULTIPLIER="${SHORTLIST_MULTIPLIER:-10}"

# Backward-compatible alias for older shell snippets that exported MAIL.
MAIL_USER="${MAIL_USER:-${MAIL:-}}"
MAIL_TYPE="${MAIL_TYPE:-FAIL,END}"

# Four balanced chunks cover seeds 0-9 as 3+3+2+2.
FINAL_SEED_CHUNKS=(
  "0 1 2"
  "3 4 5"
  "6 7"
  "8 9"
)

admet_final_help() {
  cat <<'EOF'
Final ADMET benchmark helpers

Usage:
  source code/run_final_commands.sh
  submit_final_chunk 0              # Deep Ensemble and MC-Dropout for seed chunk 0
  submit_final_backend_seeds de "0 1 2"
  submit_final_backend_seeds mc "0 1 2"
  generate_final_splits
  validate_final_roots
  run_final_paired_analysis
  run_final_compute_report
  watch_final_jobs
  check_final_progress

Seed chunks:
  0: seeds 0 1 2
  1: seeds 3 4 5
  2: seeds 6 7
  3: seeds 8 9

Environment:
  REPO, SHARED_ROOT, SIF, SPLIT_ROOT, DE_OUT_ROOT, MC_OUT_ROOT
  MAIL_USER and MAIL_TYPE are optional.
EOF
}

_mail_sbatch_args() {
  if [[ -n "${MAIL_USER:-}" ]]; then
    printf '%s\n' "--mail-user=$MAIL_USER" "--mail-type=$MAIL_TYPE"
  fi
}

_submit_backend_seed() {
  local backend="$1"
  local seed="$2"
  local job_prefix script out_root log_root extra_args_line
  local -a mail_args=()

  mapfile -t mail_args < <(_mail_sbatch_args)
  extra_args_line=""

  case "$backend" in
    de|deep_ensemble)
      job_prefix="de_final"
      script="/work/code/ensemble/run_active_learning.py"
      out_root="$DE_OUT_ROOT"
      log_root="$SHARED_ROOT/logs/de_final"
      extra_args_line=$(printf '    --ensemble_size %s \\\n' "$ENSEMBLE_SIZE")
      ;;
    mc|mc_dropout)
      job_prefix="mc_final"
      script="/work/code/mc_dropout/run_active_learning.py"
      out_root="$MC_OUT_ROOT"
      log_root="$SHARED_ROOT/logs/mc_final"
      ;;
    *)
      echo "Unknown backend '$backend'. Use 'de' or 'mc'." >&2
      return 2
      ;;
  esac

  mkdir -p "$log_root/slurm"
  sbatch \
    --job-name="${job_prefix}_s${seed}" \
    --gres=gpu:1 \
    --cpus-per-task=8 \
    --mem=32G \
    --output="$log_root/slurm/${job_prefix}_s${seed}_%j.out" \
    --error="$log_root/slurm/${job_prefix}_s${seed}_%j.err" \
    "${mail_args[@]}" \
    --wrap="
set -eu
HF_TMP=$log_root/hf_s${seed}
mkdir -p \$HF_TMP
singularity exec --nv \\
  -B $REPO:/work \\
  -B $out_root:$out_root \\
  -B $SPLIT_ROOT:$SPLIT_ROOT \\
  -B \$HF_TMP:\$HF_TMP \\
  $SIF \\
  env PYTHONNOUSERSITE=1 \\
      HF_HOME=\$HF_TMP \\
      HF_DATASETS_CACHE=\$HF_TMP/datasets \\
      HF_HUB_CACHE=\$HF_TMP/hub \\
  python $script \\
    --mode paper \\
    --device cuda \\
    --seeds $seed \\
    --endpoints all \\
    --split_mode $SPLIT_MODE \\
$extra_args_line    --acq_methods $ACQ_METHODS \\
    --max_rounds $MAX_ROUNDS \\
    --shortlist_multiplier $SHORTLIST_MULTIPLIER \\
    --split_root $SPLIT_ROOT \\
    --out_root $out_root \\
    --no_uncert_hist
"
}

submit_final_backend_seeds() {
  local backend="$1"
  local seeds="$2"
  local seed

  for seed in $seeds; do
    _submit_backend_seed "$backend" "$seed"
    echo "submitted backend=$backend seed=$seed"
  done
}

submit_final_chunk() {
  local chunk_index="$1"
  local seeds="${FINAL_SEED_CHUNKS[$chunk_index]:-}"

  if [[ -z "$seeds" ]]; then
    echo "Unknown chunk '$chunk_index'. Valid chunks are 0, 1, 2, and 3." >&2
    return 2
  fi

  submit_final_backend_seeds de "$seeds"
  submit_final_backend_seeds mc "$seeds"
}

generate_final_splits() {
  local hf_tmp="$SHARED_ROOT/logs/splits_final/hf"
  mkdir -p "$SHARED_ROOT/logs/splits_final" "$hf_tmp"

  singularity exec --nv \
    -B "$REPO:/work" \
    -B "$hf_tmp:$hf_tmp" \
    "$SIF" \
    env PYTHONNOUSERSITE=1 \
        HF_HOME="$hf_tmp" \
        HF_DATASETS_CACHE="$hf_tmp/datasets" \
        HF_HUB_CACHE="$hf_tmp/hub" \
    python /work/code/shared/shared_splits.py \
      --endpoints all \
      --seeds "0,1,2,3,4,5,6,7,8,9" \
      --split_mode "$SPLIT_MODE" \
      --out_root "$SPLIT_ROOT" \
    2>&1 | tee "$SHARED_ROOT/logs/splits_final/generate_splits.log"
}

validate_final_roots() {
  local log_dir="$SHARED_ROOT/logs/validation_final"
  mkdir -p "$log_dir"

  singularity exec \
    -B "$REPO:/work" \
    -B "$DE_OUT_ROOT:$DE_OUT_ROOT" \
    "$SIF" \
    env PYTHONNOUSERSITE=1 \
    python /work/code/shared/schema_validator.py \
      --out_root "$DE_OUT_ROOT" \
      --verbose \
    2>&1 | tee "$log_dir/schema_de.log"

  singularity exec \
    -B "$REPO:/work" \
    -B "$MC_OUT_ROOT:$MC_OUT_ROOT" \
    "$SIF" \
    env PYTHONNOUSERSITE=1 \
    python /work/code/shared/schema_validator.py \
      --out_root "$MC_OUT_ROOT" \
      --verbose \
    2>&1 | tee "$log_dir/schema_mc.log"

  singularity exec \
    -B "$REPO:/work" \
    -B "$DE_OUT_ROOT:$DE_OUT_ROOT" \
    -B "$MC_OUT_ROOT:$MC_OUT_ROOT" \
    "$SIF" \
    env PYTHONNOUSERSITE=1 \
    python /work/code/shared/schema_validator.py \
      --out_root_a "$DE_OUT_ROOT" \
      --out_root_b "$MC_OUT_ROOT" \
      --check_no_overlap \
    2>&1 | tee "$log_dir/no_overlap.log"

  singularity exec \
    -B "$REPO:/work" \
    -B "$DE_OUT_ROOT:$DE_OUT_ROOT" \
    -B "$MC_OUT_ROOT:$MC_OUT_ROOT" \
    "$SIF" \
    env PYTHONNOUSERSITE=1 \
    python /work/code/shared/joint_validator.py \
      --root_a "$MC_OUT_ROOT" \
      --root_b "$DE_OUT_ROOT" \
      --name_a mc_dropout \
      --name_b deep_ensemble \
      --no_columns \
      --verbose \
    2>&1 | tee "$log_dir/joint_validator.log"
}

run_final_paired_analysis() {
  local out_dir="$SHARED_ROOT/out_analysis_final"
  local log_dir="$SHARED_ROOT/logs/analysis_final"
  mkdir -p "$out_dir" "$log_dir"

  python "$REPO/code/shared/paired_analysis.py" \
    --root_a "$MC_OUT_ROOT" \
    --root_b "$DE_OUT_ROOT" \
    --name_a mc_dropout \
    --name_b deep_ensemble \
    --split_mode "$SPLIT_MODE" \
    --seeds "0,1,2,3,4,5,6,7,8,9" \
    --out_dir "$out_dir" \
    2>&1 | tee "$log_dir/paired_analysis.log"
}

run_final_compute_report() {
  local out_dir="$SHARED_ROOT/out_compute_report_final"
  local log_dir="$SHARED_ROOT/logs/compute_report_final"
  mkdir -p "$out_dir" "$log_dir"

  python "$REPO/code/shared/compute_report.py" \
    --root_a "$MC_OUT_ROOT" \
    --root_b "$DE_OUT_ROOT" \
    --name_a mc_dropout \
    --name_b deep_ensemble \
    --out_dir "$out_dir" \
    2>&1 | tee "$log_dir/compute_report.log"
}

watch_final_jobs() {
  squeue -u "$USER" -o "%.10i %.24j %.2t %.10M %.10l %R"
}

check_final_progress() {
  echo "Deep Ensemble seeds with split metadata:"
  find "$DE_OUT_ROOT" -name "split_meta.json" 2>/dev/null | \
    grep -oE 'seed[0-9]+' | sort -u || echo "(none)"

  echo "MC-Dropout seeds with split metadata:"
  find "$MC_OUT_ROOT" -name "split_meta.json" 2>/dev/null | \
    grep -oE 'seed[0-9]+' | sort -u || echo "(none)"
}

# Compatibility aliases for older notes in STATUS.md.
_submit_de_seeds() { submit_final_backend_seeds de "$1"; }
_submit_mc_seeds() { submit_final_backend_seeds mc "$1"; }
_step0_generate_splits() { generate_final_splits; }
_step3_validate() { validate_final_roots; }
_step4_analysis() { run_final_paired_analysis; }
_step5_compute_report() { run_final_compute_report; }
_watch_jobs() { watch_final_jobs; }
_check_progress() { check_final_progress; }

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  admet_final_help
fi

#!/usr/bin/env bash
# Final full-run command templates for the joint MC-Dropout / Deep Ensemble benchmark.
#
# DO NOT EXECUTE THIS FILE DIRECTLY. Source it, then call the function you need.
#   source code/run_final_commands.sh
#
# Required order:
#   Step 0 — Generate shared split artifacts (once, before either backend)  [DONE]
#   Step 1 — Deep Ensemble final run
#   Step 2 — MC-Dropout final run
#   Step 3 — Validation  (Viktor only, after all jobs finish)
#   Step 4 — Analysis    (Viktor only, after validation passes)

# ---------------------------------------------------------------------------
# PER-COLLABORATOR SETTINGS — edit these before sourcing
# ---------------------------------------------------------------------------
#
# REPO   : path to YOUR local clone of the code repository
# MAIL   : YOUR email address for SLURM job notifications
#
# Override from the shell before sourcing, e.g.:
#   MAIL="friend@uni.edu" REPO="$HOME/manu" source code/run_final_commands.sh

REPO="${REPO:-$HOME/manu}"
MAIL="${MAIL:-viktornajdovski00@gmail.com}"

# ---------------------------------------------------------------------------
# SHARED PATHS — same for all collaborators
# ---------------------------------------------------------------------------
#
# All outputs land in Viktor's project directory on the shared filesystem.
# Viktor must grant group write access to out_ensemble_final/ and
# out_mc_dropout_final/ before friends submit their jobs:
#
#   chmod -R g+rwx /home/hpc/users/viktor.najdovski/manu/out_ensemble_final
#   chmod -R g+rwx /home/hpc/users/viktor.najdovski/manu/out_mc_dropout_final
#   chmod -R g+rwx /home/hpc/users/viktor.najdovski/manu/logs

SHARED_ROOT="/home/hpc/users/viktor.najdovski/manu"
SIF="$SHARED_ROOT/images/active-learning.sif"
SPLIT_ROOT="$SHARED_ROOT/outputs_splits_final"
DE_OUT_ROOT="$SHARED_ROOT/out_ensemble_final"
MC_OUT_ROOT="$SHARED_ROOT/out_mc_dropout_final"

SPLIT_MODE="cluster"
ACQ_METHODS="random,epistemic,noiseaware,covdrop,batchbald,badge,coreset"
ENSEMBLE_SIZE=5
MAX_ROUNDS=10

# ---------------------------------------------------------------------------
# 4-WAY SEED SPLIT
# ---------------------------------------------------------------------------
#
# Seeds 0-9 split across 4 collaborators (3+3+2+2, most balanced possible).
# Each person submits 2 backends × N seeds = N×2 SLURM jobs.
#
#   Viktor   (seeds 0,1,2): source code/run_final_commands.sh && _submit_viktor
#   Friend 1 (seeds 3,4,5): source code/run_final_commands.sh && _submit_friend1
#   Friend 2 (seeds 6,7  ): source code/run_final_commands.sh && _submit_friend2
#   Friend 3 (seeds 8,9  ): source code/run_final_commands.sh && _submit_friend3
#
# Prerequisites (all collaborators):
#   1. Clone the repo:  git clone <repo_url> ~/manu   (or use a shared path)
#   2. Confirm access:  ls /home/hpc/users/viktor.najdovski/manu/outputs_splits_final/
#   3. Set MAIL before sourcing, e.g.:
#        MAIL="friend@uni.edu" source ~/manu/code/run_final_commands.sh

_submit_viktor()  { _submit_de_seeds "0 1 2"; _submit_mc_seeds "0 1 2"; }
_submit_friend1() { _submit_de_seeds "3 4 5"; _submit_mc_seeds "3 4 5"; }
_submit_friend2() { _submit_de_seeds "6 7";   _submit_mc_seeds "6 7";   }
_submit_friend3() { _submit_de_seeds "8 9";   _submit_mc_seeds "8 9";   }

# ---------------------------------------------------------------------------
# Core SLURM submit functions (called by the per-collaborator wrappers above)
# ---------------------------------------------------------------------------

_submit_de_seeds() {
  # $1 : space-separated seed list, e.g. "0 1 2"
  local SEEDS=($1)
  mkdir -p "$SHARED_ROOT/logs/de_final/slurm"
  for SEED in "${SEEDS[@]}"; do
    sbatch \
      --job-name="de_final_s${SEED}" \
      --gres=gpu:1 \
      --cpus-per-task=8 \
      --mem=32G \
      --output="$SHARED_ROOT/logs/de_final/slurm/de_s${SEED}_%j.out" \
      --error="$SHARED_ROOT/logs/de_final/slurm/de_s${SEED}_%j.err" \
      --mail-user="$MAIL" \
      --mail-type=FAIL,END \
      --wrap="
set -eu
HF_TMP=$SHARED_ROOT/logs/de_final/hf_s${SEED}
mkdir -p \$HF_TMP
singularity exec --nv \\
  -B $REPO:/work \\
  -B $DE_OUT_ROOT:$DE_OUT_ROOT \\
  -B $SPLIT_ROOT:$SPLIT_ROOT \\
  -B \$HF_TMP:\$HF_TMP \\
  $SIF \\
  env PYTHONNOUSERSITE=1 \\
      HF_HOME=\$HF_TMP \\
      HF_DATASETS_CACHE=\$HF_TMP/datasets \\
      HF_HUB_CACHE=\$HF_TMP/hub \\
  python /work/code/ensemble/run_active_learning.py \\
    --mode paper \\
    --device cuda \\
    --seeds $SEED \\
    --endpoints all \\
    --split_mode $SPLIT_MODE \\
    --ensemble_size $ENSEMBLE_SIZE \\
    --acq_methods $ACQ_METHODS \\
    --max_rounds $MAX_ROUNDS \\
    --shortlist_multiplier 10 \\
    --split_root $SPLIT_ROOT \\
    --out_root $DE_OUT_ROOT \\
    --no_uncert_hist
"
    echo "Submitted Deep Ensemble seed ${SEED}"
  done
}

_submit_mc_seeds() {
  # $1 : space-separated seed list, e.g. "0 1 2"
  local SEEDS=($1)
  mkdir -p "$SHARED_ROOT/logs/mc_final/slurm"
  for SEED in "${SEEDS[@]}"; do
    sbatch \
      --job-name="mc_final_s${SEED}" \
      --gres=gpu:1 \
      --cpus-per-task=8 \
      --mem=32G \
      --output="$SHARED_ROOT/logs/mc_final/slurm/mc_s${SEED}_%j.out" \
      --error="$SHARED_ROOT/logs/mc_final/slurm/mc_s${SEED}_%j.err" \
      --mail-user="$MAIL" \
      --mail-type=FAIL,END \
      --wrap="
set -eu
HF_TMP=$SHARED_ROOT/logs/mc_final/hf_s${SEED}
mkdir -p \$HF_TMP
singularity exec --nv \\
  -B $REPO:/work \\
  -B $MC_OUT_ROOT:$MC_OUT_ROOT \\
  -B $SPLIT_ROOT:$SPLIT_ROOT \\
  -B \$HF_TMP:\$HF_TMP \\
  $SIF \\
  env PYTHONNOUSERSITE=1 \\
      HF_HOME=\$HF_TMP \\
      HF_DATASETS_CACHE=\$HF_TMP/datasets \\
      HF_HUB_CACHE=\$HF_TMP/hub \\
  python /work/code/mc_dropout/run_active_learning.py \\
    --mode paper \\
    --device cuda \\
    --seeds $SEED \\
    --endpoints all \\
    --split_mode $SPLIT_MODE \\
    --acq_methods $ACQ_METHODS \\
    --max_rounds $MAX_ROUNDS \\
    --shortlist_multiplier 10 \\
    --split_root $SPLIT_ROOT \\
    --out_root $MC_OUT_ROOT \\
    --no_uncert_hist
"
    echo "Submitted MC-Dropout seed ${SEED}"
  done
}

# ---------------------------------------------------------------------------
# Step 0 — Generate shared split artifacts  [ALREADY DONE — do not re-run]
# ---------------------------------------------------------------------------

_step0_generate_splits() {
  local HF_TMP="$SHARED_ROOT/logs/splits_final/hf"
  mkdir -p "$SHARED_ROOT/logs/splits_final" "$HF_TMP"

  singularity exec --nv \
    -B "$REPO:/work" \
    -B "$HF_TMP:$HF_TMP" \
    "$SIF" \
    env PYTHONNOUSERSITE=1 \
        HF_HOME="$HF_TMP" \
        HF_DATASETS_CACHE="$HF_TMP/datasets" \
        HF_HUB_CACHE="$HF_TMP/hub" \
    python /work/code/shared/shared_splits.py \
      --endpoints all \
      --seeds "0,1,2,3,4,5,6,7,8,9" \
      --split_mode "$SPLIT_MODE" \
      --out_root "$SPLIT_ROOT" \
    2>&1 | tee "$SHARED_ROOT/logs/splits_final/generate_splits.log"
}

# ---------------------------------------------------------------------------
# Step 3 — Validation  (Viktor only, after all 20 jobs finish)
# ---------------------------------------------------------------------------

_step3_validate() {
  local LOGDIR="$SHARED_ROOT/logs/validation_final"
  mkdir -p "$LOGDIR"

  echo "--- Schema: Deep Ensemble ---"
  singularity exec \
    -B "$REPO:/work" \
    -B "$DE_OUT_ROOT:$DE_OUT_ROOT" \
    "$SIF" \
    env PYTHONNOUSERSITE=1 \
    python /work/code/shared/schema_validator.py \
      --out_root "$DE_OUT_ROOT" \
      --verbose \
    2>&1 | tee "$LOGDIR/schema_de.log"

  echo "--- Schema: MC-Dropout ---"
  singularity exec \
    -B "$REPO:/work" \
    -B "$MC_OUT_ROOT:$MC_OUT_ROOT" \
    "$SIF" \
    env PYTHONNOUSERSITE=1 \
    python /work/code/shared/schema_validator.py \
      --out_root "$MC_OUT_ROOT" \
      --verbose \
    2>&1 | tee "$LOGDIR/schema_mc.log"

  echo "--- No-overlap check ---"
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
    2>&1 | tee "$LOGDIR/no_overlap.log"

  echo "--- Joint protocol validator ---"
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
    2>&1 | tee "$LOGDIR/joint_validator.log"
}

# ---------------------------------------------------------------------------
# Step 4 — Paired statistical analysis  (Viktor only, after validation passes)
# ---------------------------------------------------------------------------

_step4_analysis() {
  local ANA_OUT="$SHARED_ROOT/out_analysis_final"
  local LOGDIR="$SHARED_ROOT/logs/analysis_final"
  mkdir -p "$ANA_OUT" "$LOGDIR"

  python "$REPO/code/shared/paired_analysis.py" \
    --root_a "$MC_OUT_ROOT" \
    --root_b "$DE_OUT_ROOT" \
    --name_a mc_dropout \
    --name_b deep_ensemble \
    --split_mode "$SPLIT_MODE" \
    --seeds "0,1,2,3,4,5,6,7,8,9" \
    --out_dir "$ANA_OUT" \
    2>&1 | tee "$LOGDIR/paired_analysis.log"
}

# ---------------------------------------------------------------------------
# Step 5 — Compute-aware reporting  (Viktor only, after analysis)
# ---------------------------------------------------------------------------

_step5_compute_report() {
  local REPORT_OUT="$SHARED_ROOT/out_compute_report_final"
  local LOGDIR="$SHARED_ROOT/logs/compute_report_final"
  mkdir -p "$REPORT_OUT" "$LOGDIR"

  python "$REPO/code/shared/compute_report.py" \
    --root_a "$MC_OUT_ROOT" \
    --root_b "$DE_OUT_ROOT" \
    --name_a mc_dropout \
    --name_b deep_ensemble \
    --out_dir "$REPORT_OUT" \
    2>&1 | tee "$LOGDIR/compute_report.log"
}

# ---------------------------------------------------------------------------
# Monitoring helpers
# ---------------------------------------------------------------------------

_watch_jobs() {
  squeue -u "$USER" -o "%.10i %.20j %.2t %.10M %.10l %R"
}

_check_progress() {
  echo "=== Deep Ensemble seeds written ==="
  find "$DE_OUT_ROOT" -name "split_meta.json" 2>/dev/null | \
    grep -oP 'seed\d+' | sort -u || echo "(none yet)"
  echo "=== MC-Dropout seeds written ==="
  find "$MC_OUT_ROOT" -name "split_meta.json" 2>/dev/null | \
    grep -oP 'seed\d+' | sort -u || echo "(none yet)"
}

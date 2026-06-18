# CLAUDE.md

## Purpose

This repository implements Bayesian active learning for ADMET regression. The immediate engineering goal is to refactor the codebase into a cleaner, smaller, more readable structure **without changing the scientific protocol**.

The main refactor target is MC-Dropout. The current MC-Dropout backend has separate endpoint scripts with heavy duplication. The goal is to replace endpoint-specific copies with a unified MC-Dropout entrypoint plus shared reusable modules, matching the already cleaner Deep Ensemble organization.

The paper-level scientific goal remains a protocol-matched comparison between:

* `mc_dropout`: one stochastic-dropout model per method/seed/endpoint/round.
* `deep_ensemble`: multiple independently initialized deterministic members, evaluated with `eval()` and `torch.no_grad()`.

Final claims must come only from reruns under the same locked protocol, shared split artifacts, compatible schemas, paired validation, and paired statistical analysis.

## Default Codex behavior

1. Read `AGENTS.md` and `STATUS.md` before editing.
2. Work only on the current active task in `STATUS.md`.
3. Do not implement future tasks or opportunistic improvements.
4. Preserve the locked scientific protocol unless the user explicitly changes it.
5. Prefer small, reviewable refactor steps over broad rewrites.
6. Keep generated outputs out of git unless explicitly requested.
7. Run the smallest relevant validation before marking a task complete.
8. Update `STATUS.md` after every completed or blocked task.
9. Stop after the active task is complete, blocked, or waiting for a long run.

## Non-negotiable scientific invariants

Do not change these during refactoring:

```text
dataset = OpenADMET ExpansionRx
task_type = independent regression per endpoint
split_mode = cluster
seeds = 0,1,2,3,4,5,6,7,8,9
deep_ensemble_size = 5
mc_passes_acq = preserve existing default, otherwise 96
mc_passes_eval = preserve existing default, otherwise 128
initial_labeled_size = preserve existing endpoint-specific values
acq_size = preserve existing value, approximately 48
max_rounds = preserve existing value, approximately 10
target_coverage = 0.95
max_conformal_bins = 4
min_conformal_bin_size = 12
shortlist_multiplier = 10
```

Endpoint list to preserve:

```text
LogD
KSOL
HLM CLint
MLM CLint
Caco-2 Papp A->B / A>B
Caco-2 Efflux Ratio / Caco-2 Permeability Efflux
MPPB
MBPB
MGMB
```

For a matched seed and endpoint:

* Both backends must use the same train pool.
* Both backends must use the same validation set.
* Both backends must use the same test set.
* Both backends must use the same initial labeled set.
* Both backends must use the same target transform.
* Both backends must use validation-only conformal calibration.
* Both backends must report metrics in original target units.
* Both backends must use compatible prediction, acquisition, metadata, summary, and analysis schemas.
* Random acquisition must be backend-independent and select identical molecules for the same seed, endpoint, and round when states match.
* Test data must never be used for tuning, calibration, model selection, early stopping decisions, or acquisition decisions.

## Refactoring objective

Refactor for maintainability while preserving behavior.

Primary target:

```text
Replace many duplicated MC-Dropout endpoint scripts with one unified entrypoint:

code/mc-dropout/run_active_learning.py
```

The unified MC-Dropout entrypoint must accept endpoint selection through CLI arguments instead of requiring a separate script per endpoint.

Required CLI shape:

```text
python code/mc-dropout/run_active_learning.py \
  --mode full \
  --device cuda \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --endpoints LogD,KSOL,"HLM CLint","MLM CLint","Caco-2 Papp A->B","Caco-2 Permeability Efflux",MPPB,MBPB,MGMB \
  --split_mode cluster \
  --split_root outputs_splits_final \
  --out_root out_mc_dropout_final \
  --acq_methods random,epistemic,noiseaware,covdrop,batchbald,badge,coreset \
  --max_rounds 10
```

Also support fast smoke settings:

```text
python code/mc-dropout/run_active_learning.py \
  --mode fast \
  --device cpu \
  --seeds 0 \
  --endpoints LogD \
  --split_mode cluster \
  --split_root /tmp/admet_splits_smoke \
  --out_root /tmp/admet_mc_refactor_smoke \
  --acq_methods random,epistemic \
  --max_rounds 1
```

## Target code organization

Prefer this layout unless the existing repository makes a minor variation clearly safer:

```text
code/
  shared/
    __init__.py
    protocol.py
    endpoints.py
    featurize.py
    transforms.py
    model.py
    metrics.py
    calibration.py
    acquisition.py
    splits.py
    io_schema.py

  mc-dropout/
    run_active_learning.py
    mc_predict.py
    mc_config.py
    mc_run.sh

  ensemble/
    run_active_learning.py
    train_deep_ensemble.py
    ensemble_predict.py
    ensemble_config.py
    final_protocol.py
    shared_splits.py

  analysis/
    joint_validator.py
    schema_validator.py
    paired_analysis.py
    compute_report.py
    latex_results.py
    bootstrap_paired.py
```

Rules:

* Extract duplicated logic from MC-Dropout endpoint scripts into shared modules.
* Prefer moving/copying verified logic first, then deleting duplication only after smoke tests pass.
* Keep compatibility shims if old scripts are still useful, but they should call the unified entrypoint instead of containing full duplicated pipelines.
* Avoid import paths that are invalid Python package names. If needed, use a safe importable package name such as `code/mc_dropout/` while preserving legacy wrapper scripts under `code/mc-dropout/`.
* Do not change model architecture, target transforms, AL schedule, metric definitions, split generation, calibration semantics, or acquisition definitions as part of cleanup.
* Do not silently modify old result files.

## Backend definitions

### MC-Dropout

Required behavior:

* Train one stochastic model per method/seed/endpoint/round.
* Use dropout-active stochastic inference for uncertainty.
* Preserve established MC pass counts.
* Preserve warm-start/cold-start behavior already verified for the project.
* Write metadata identifying the backend as MC-Dropout.

Metadata must include:

```text
backend = mc_dropout
uncertainty_backend = mc_dropout
ensemble_size = 0 or NA
member_seeds = NA
mc_passes_acq = configured acquisition MC passes
mc_passes_eval = configured evaluation MC passes
```

### Deep Ensemble

Required behavior:

* Train `M` independent deterministic members.
* Final experiment default: `M = 5`.
* Smoke default: `M = 2`.
* Use deterministic `eval()` inference.
* Use `torch.no_grad()` during prediction.
* Do not activate MC-Dropout stochastic inference.
* Do not treat ensemble members as MC passes.

Metadata must include:

```text
backend = deep_ensemble
uncertainty_backend = ensemble
ensemble_size = M
member_seeds = deterministic list
mc_passes_acq = 0 or NA
mc_passes_eval = 0 or NA
```

## Output roots and schemas

Final output roots:

```text
out_mc_dropout_final/
out_ensemble_final/
```

Shared split root:

```text
outputs_splits_final/
```

Prediction CSVs must contain compatible columns for paired analysis, including:

```text
seed
endpoint
backend
method
round
labeled
test_idx
smiles
y_true
y_true_t
pred_mean_t
y_pred
lower_t
upper_t
lower
upper
aleatoric_var
epistemic_var
total_var
interval_var_t
mutual_info
covered
abs_error
sq_error
calibration_mode
uncertainty_backend
ensemble_size
member_seeds
mc_passes_acq
mc_passes_eval
```

Acquisition CSVs must include enough information to debug selections:

```text
seed
endpoint
method
backend
round
selection_rank
pool_idx
smiles
true_label
epistemic_var
aleatoric_var
total_var
mutual_info
ensemble_size
member_seeds
mc_passes_acq
mc_passes_eval
```

Run metadata JSON must include:

```text
backend
uncertainty_backend
seed
endpoint
method
round
split_mode
split_artifact_paths
initial_labeled_artifact_path
target_transform
calibration_mode
warm_start_or_cold_start
dataset
device
cuda_available
created_at
```

## Validation gates

Minimum checks for any Python refactor:

```bash
python3 -m py_compile code/shared/*.py
python3 -m py_compile code/ensemble/*.py
python3 -m py_compile code/mc-dropout/*.py
```

If a new importable package is added:

```bash
python3 - <<'PY'
import sys
sys.path.insert(0, "code")
import shared
print("shared import OK")
PY
```

Required MC-Dropout refactor smoke:

```bash
singularity exec --nv -B "$PWD:/work" -B /tmp:/tmp images/active-learning.sif \
  env PYTHONNOUSERSITE=1 HF_HOME=/tmp/admet_refactor_hf \
  HF_DATASETS_CACHE=/tmp/admet_refactor_hf/datasets \
  HF_HUB_CACHE=/tmp/admet_refactor_hf/hub \
  python /work/code/mc-dropout/run_active_learning.py \
    --mode fast \
    --device cuda \
    --seeds 0 \
    --endpoints LogD \
    --split_mode cluster \
    --split_root /tmp/admet_splits_smoke \
    --out_root /tmp/admet_mc_refactor_smoke \
    --acq_methods random,epistemic \
    --max_rounds 1
```

Required joint smoke after MC-Dropout refactor:

```bash
singularity exec --nv -B "$PWD:/work" -B /tmp:/tmp images/active-learning.sif \
  env PYTHONNOUSERSITE=1 HF_HOME=/tmp/admet_refactor_hf \
  python /work/code/ensemble/joint_validator.py \
    --root_a /tmp/admet_mc_refactor_smoke \
    --root_b /tmp/admet_de_joint_smoke \
    --name_a mc_dropout \
    --name_b deep_ensemble \
    --max_round 1 \
    --verbose
```

If the Deep Ensemble smoke root does not exist, generate it using the existing Deep Ensemble fast command first.

## SLURM and multi-account run policy

Full runs are expensive. Do not submit SLURM jobs unless the user explicitly asks.

When preparing distributed SLURM commands:

* Generate commands and job scripts only after refactor validation passes.
* Do not auto-submit.
* Respect the one-active-job-per-account constraint by producing a wave-based manifest.
* Each collaborator must use their own account and must have permission to use the project, data, container image, and output directories.
* Do not ask for or share passwords, tokens, SSH keys, or private credentials.
* Do not hide who ran what. Record account label, command, job ID, output root, and logs in `STATUS.md` or a run manifest.
* Avoid overlapping writes. Multiple jobs may read the same split artifacts, but outputs must be namespaced safely.
* Prefer one job per account per wave, with each job running a sequential chunk of seeds/endpoints.

The command-generation task should create:

```text
RUN_FINAL_DISTRIBUTED.md
slurm/final/*.sbatch
runs/final_job_manifest.tsv
```

The manifest should include:

```text
wave
account_label
backend
seeds
endpoints
methods
sbatch_file
submit_command
expected_output_root
log_dir
status
job_id
```

## Result analysis rules

Final analysis must happen only after both final roots exist and validators pass.

Required analysis:

1. Schema validation for both roots.
2. Joint backend validation.
3. Paired bootstrap / paired statistical analysis.
4. Compute-aware reporting.
5. Final concise interpretation with uncertainty, not overclaiming.

Required comparisons:

* MC-Dropout vs Deep Ensemble by matched acquisition method.
* Each non-random acquisition method vs random within MC-Dropout.
* Each non-random acquisition method vs random within Deep Ensemble.

Metric interpretation:

* RMSE, MAE, NLL, AvgIntWidth, and ACE95: lower is better.
* PICP95: closer to 0.95 is better, not automatically larger.
* Interval width is only better when coverage is acceptable.
* Do not claim active learning beats random unless paired analysis supports it.
* Do not claim Deep Ensemble beats MC-Dropout unless paired analysis supports it.
* Primary comparison is protocol-matched, not compute-matched.

## Git and artifact hygiene

Usually keep these out of git:

```text
runs*/
out/
out_mc_dropout_final/
out_ensemble_final/
outputs/
outputs_predictions/
outputs_acquisition/
outputs_splits/
outputs_splits_final/
outputs_summary/
hf_home/
transformers/
datasets/
__pycache__/
*.pyc
*.pt
*.pth
*.ckpt
*.sif
*.log
```

Commit source code, small configs, small metadata, `AGENTS.md`, `STATUS.md`, and paper text.

## Standard continuation prompt

```text
Read AGENTS.md and STATUS.md.

Continue with only the current active task in STATUS.md.

Do not implement future tasks or opportunistic improvements.

The immediate project priority is codebase refactoring:
- reduce MC-Dropout endpoint-script duplication,
- build a unified MC-Dropout entrypoint,
- extract shared reusable modules only where they preserve behavior,
- keep final scientific protocol unchanged.

Preserve:
- same dataset,
- same endpoint list,
- same cluster split protocol,
- same immutable split artifacts,
- same initial labeled set per seed and endpoint,
- same target transform,
- same AL schedule,
- same calibration/metric logic,
- compatible output schemas.

Do not submit SLURM jobs unless explicitly instructed.

Run the smallest relevant validation listed for the active task. Fix only failures caused by the active task.

When done, update STATUS.md with:
- task status,
- files changed,
- tests run,
- short completion notes,
- verified protocol details if discovered,
- current risks/blockers,
- next task promoted only if the current task is truly complete.

Then stop.
```

# AGENTS.md

## Purpose

This repository implements Bayesian active learning for ADMET regression and the
matched MC-Dropout vs Deep Ensemble benchmark behind the manuscript.

The MC-Dropout refactor is complete: the canonical entrypoint is
`code/mc_dropout/run_active_learning.py`, with shared protocol, split, validation,
and analysis utilities under `code/shared/`. Current work is manuscript and
supplement preparation plus light repository cleanup. Keep changes small and
reviewable, and never alter the locked scientific protocol unless the user
explicitly asks.

The paper-level comparison is protocol-matched (not compute-matched) between:

* `mc_dropout`: one stochastic-dropout model per method/seed/endpoint/round.
* `deep_ensemble`: multiple independently initialized deterministic members,
  evaluated with `eval()` and `torch.no_grad()`.

Final claims must come only from reruns under the same locked protocol, shared
split artifacts, compatible schemas, and paired statistical analysis.

## Default agent behavior

1. Read `AGENTS.md` and `STATUS.md` before editing.
2. Work only on the current active task in `STATUS.md`.
3. Do not implement future tasks or opportunistic improvements.
4. Preserve the locked scientific protocol unless the user explicitly changes it.
5. Keep generated outputs out of git unless explicitly requested.
6. Run the smallest relevant validation before marking a task complete.
7. Update `STATUS.md` after every completed or blocked task.
8. Stop after the active task is complete, blocked, or waiting for a long run.

## Non-negotiable scientific invariants

Do not change these:

```text
dataset = OpenADMET ExpansionRx
task_type = independent regression per endpoint
split_mode = cluster
seeds = 0,1,2,3,4,5,6,7,8,9
deep_ensemble_size = 5
mc_passes_acq = 96
mc_passes_eval = 128
initial_labeled_size = endpoint-specific locked split artifact
acq_size = 48
max_rounds = 10
target_coverage = 0.95
max_conformal_bins = 4
min_conformal_bin_size = 12
shortlist_multiplier = 10
```

Endpoint list (canonical names):

```text
LogD
KSOL
HLM CLint
MLM CLint
Caco-2 Papp A->B
Caco-2 Permeability Efflux
MPPB
MBPB
MGMB
```

Paper-level results use eight endpoints: all of the above except MGMB, which is
retained for split/protocol audits only.

For a matched seed and endpoint:

* Both backends use the same train pool, validation set, test set, initial
  labeled set, and target transform.
* Both backends use validation-only conformal calibration and report metrics in
  original target units.
* Prediction, acquisition, metadata, summary, and analysis schemas remain
  compatible.
* Random acquisition is backend-independent and selects identical molecules for
  the same seed, endpoint, and round when states match.
* Test data is never used for tuning, calibration, model selection, early
  stopping, acquisition decisions, or run filtering.

## Backend definitions

### MC-Dropout

* Train one stochastic model per method/seed/endpoint/round.
* Use dropout-active stochastic inference for uncertainty.
* Preserve established MC pass counts and warm-start/cold-start behavior.

Metadata: `backend = mc_dropout`, `uncertainty_backend = mc_dropout`,
`ensemble_size = 0 or NA`, `member_seeds = NA`, `mc_passes_acq`, `mc_passes_eval`.

### Deep Ensemble

* Train `M` independent deterministic members (`M = 5` final, `M = 2` smoke).
* Use deterministic `eval()` inference under `torch.no_grad()`.
* Do not activate MC-Dropout stochastic inference or treat members as MC passes.

Metadata: `backend = deep_ensemble`, `uncertainty_backend = ensemble`,
`ensemble_size = M`, `member_seeds = deterministic list`, `mc_passes_acq = 0/NA`,
`mc_passes_eval = 0/NA`.

## Code organization

```text
code/
  shared/        ← backend-neutral; used by both backends and analysis
    final_protocol.py  shared_splits.py  joint_validator.py
    schema_validator.py  paired_analysis.py  compute_report.py
    actionability_analysis.py  make_supplementary_artifacts.py
  mc_dropout/    ← run_active_learning.py  mc_predict.py  mc_config.py
  ensemble/      ← run_active_learning.py  train_deep_ensemble.py
                   ensemble_predict.py  ensemble_config.py  ensemble_calibration.py
  run_final_commands.sh   ← sourceable orchestration helper (both backends)
```

Do not change model architecture, target transforms, AL schedule, metric
definitions, split generation, calibration semantics, or acquisition definitions
as part of cleanup. Do not silently modify old result files.

## Output roots and schemas

Final roots: `out_mc_dropout_final/`, `out_ensemble_final/`. Shared split root:
`outputs_splits_final/`.

Prediction CSV columns required for paired analysis:

```text
seed endpoint backend method round labeled test_idx smiles
y_true y_true_t pred_mean_t y_pred lower_t upper_t lower upper
aleatoric_var epistemic_var total_var interval_var_t mutual_info
covered abs_error sq_error calibration_mode
uncertainty_backend ensemble_size member_seeds mc_passes_acq mc_passes_eval
```

Acquisition CSV columns:

```text
seed endpoint method backend round selection_rank pool_idx smiles true_label
epistemic_var aleatoric_var total_var mutual_info
ensemble_size member_seeds mc_passes_acq mc_passes_eval
```

Run metadata JSON:

```text
backend uncertainty_backend seed endpoint method round
split_mode split_artifact_paths initial_labeled_artifact_path
target_transform calibration_mode warm_start_or_cold_start
dataset device cuda_available created_at
```

## Validation gates

Minimum checks for any Python change:

```bash
python3 -m py_compile code/shared/*.py code/ensemble/*.py code/mc_dropout/*.py
python3 - <<'PY'
import sys; sys.path.insert(0, "code")
import shared; print("shared import OK")
PY
```

When a behavioral check is warranted, run the fast smoke and joint validator
through the container (`images/active-learning.sif`, `--mode fast`, `--device
cuda`, `--seeds 0`, `--endpoints LogD`, `--max_rounds 1`) before any full run.

## SLURM and multi-account run policy

Full runs are expensive. Do not submit SLURM jobs unless the user explicitly asks.

* Generate commands and job scripts only after validation passes; never auto-submit.
* Respect the one-active-job-per-account constraint via a wave-based manifest.
* Each collaborator uses their own account with permission for the project, data,
  image, and output directories.
* Do not ask for or share passwords, tokens, SSH keys, or credentials.
* Record account label, command, job ID, output root, and logs in `STATUS.md` or
  a run manifest. Namespace outputs so jobs never overlap on writes.

When asked to generate distributed commands, produce `RUN_FINAL_DISTRIBUTED.md`,
`slurm/final/*.sbatch`, and `runs/final_job_manifest.tsv` (manifest columns:
wave, account_label, backend, seeds, endpoints, methods, sbatch_file,
submit_command, expected_output_root, log_dir, status, job_id).

## Result analysis rules

Final analysis happens only after both final roots exist and validators pass:
schema validation for both roots, joint backend validation, paired
bootstrap/paired statistics, compute-aware reporting, then a concise
interpretation that reports uncertainty without overclaiming.

Required comparisons: MC-Dropout vs Deep Ensemble by matched method; each
non-random method vs random within each backend.

Metric interpretation:

* RMSE, MAE, NLL, AvgIntWidth, ACE95: lower is better.
* PICP95: closer to 0.95 is better, not automatically larger.
* Interval width is only better when coverage is acceptable.
* Do not claim active learning beats random, or one backend beats the other,
  unless paired analysis supports it. Primary comparison is protocol-matched.

## Git and artifact hygiene

Keep out of git:

```text
runs*/ out/ out_mc_dropout_final/ out_ensemble_final/ outputs*/
hf_home/ transformers/ datasets/ __pycache__/
*.pyc *.pt *.pth *.ckpt *.sif *.log
```

Commit source code, small configs, small metadata, `AGENTS.md`, `STATUS.md`, and
paper text.

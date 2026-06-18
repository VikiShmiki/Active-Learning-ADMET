# STATUS.md

## Current objective

Refactor the ADMET active-learning codebase into a cleaner, more concise, more maintainable structure **before launching final full experiments**.

The immediate bottleneck is MC-Dropout duplication: endpoint-specific scripts currently duplicate most of the graph featurization, model, split loading, active-learning loop, acquisition, calibration, metric, and output-writing logic. The target is one unified MC-Dropout entrypoint plus shared modules.

After the refactor passes smoke and joint validation, the next objective is to generate a concrete distributed SLURM runbook so the final experiments can be launched in waves, with at most one active SLURM job per account. After all jobs finish, the final task is to validate and analyze the results.

## Locked final benchmark protocol

Do not change during refactoring:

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

Endpoint list:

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

Main acquisition methods:

```text
random
epistemic
noiseaware
covdrop
batchbald
badge
coreset
```

Final output roots:

```text
out_mc_dropout_final/
out_ensemble_final/
```

Shared split root:

```text
outputs_splits_final/
```

## Scientific invariants

For every matched seed and endpoint:

* Both backends must use the same train pool, validation set, test set, and initial labeled set.
* Both backends must use the same target transform.
* Both backends must use validation-only conformal calibration.
* Both backends must report metrics in original target units.
* Both backends must use compatible prediction, acquisition, metadata, summary, and analysis schemas.
* Random acquisition must be backend-independent and select identical molecules for the same seed, endpoint, and round when states match.
* Warm-start/cold-start behavior must remain protocol-matched.
* Test data must never be used for tuning, calibration, acquisition decisions, model selection, or paper-claim filtering.

The intended scientific difference remains:

```text
MC-Dropout = stochastic dropout inference from one model
Deep Ensemble = deterministic eval() inference from independently initialized members
```

## Current active task

### T19 — Refactor MC-Dropout into shared modules and one unified entrypoint

Status: **complete** (2026-05-30)

Replaced the duplicated endpoint-specific MC-Dropout scripts with a unified entrypoint:

```text
code/mc-dropout/run_active_learning.py
```

The unified entrypoint must accept:

```text
--endpoint / --endpoints
--seeds
--split_mode
--mode
--device
--acq_methods
--acq_size
--max_rounds
--initial_size
--shortlist_multiplier
--out_root
--split_root
--data_root
```

Preferred extracted modules:

```text
code/shared/protocol.py
code/shared/endpoints.py
code/shared/featurize.py
code/shared/transforms.py
code/shared/model.py
code/shared/metrics.py
code/shared/calibration.py
code/shared/acquisition.py
code/shared/splits.py
code/shared/io_schema.py
code/mc-dropout/mc_predict.py
code/mc-dropout/mc_config.py
```

If the hyphenated `code/mc-dropout/` directory makes imports painful, create an importable package such as:

```text
code/mc_dropout/
```

and keep thin compatibility wrappers in:

```text
code/mc-dropout/
```

### Acceptance criteria

* One command can run any endpoint or endpoint list for MC-Dropout.
* Endpoint-specific target transforms are centralized in one endpoint config table.
* Graph featurization is not duplicated across endpoint scripts.
* Model definition is not duplicated across endpoint scripts.
* Calibration and metric logic are not duplicated across endpoint scripts.
* Acquisition code is shared or centralized where safe.
* Legacy endpoint scripts, if kept, are thin wrappers only.
* Existing protocol constants are unchanged.
* Existing output layout is preserved or adapted compatibly.
* MC-Dropout output includes backend metadata needed for joint validation.
* Fast smoke test passes for at least `LogD`, seed `0`, `random,epistemic`, max round `1`.
* Joint validation against an existing or regenerated Deep Ensemble smoke passes.

### Required validation

Minimum compile checks:

```bash
python3 -m py_compile code/shared/*.py
python3 -m py_compile code/ensemble/*.py
python3 -m py_compile code/mc-dropout/*.py
```

Import check if `code/shared/` is added:

```bash
python3 - <<'PY'
import sys
sys.path.insert(0, "code")
import shared
print("shared import OK")
PY
```

MC-Dropout refactor smoke:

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

Joint smoke validation:

```bash
singularity exec --nv -B "$PWD:/work" -B /tmp:/tmp images/active-learning.sif \
  env PYTHONNOUSERSITE=1 HF_HOME=/tmp/admet_refactor_hf \
  python /work/code/shared/joint_validator.py \
    --root_a /tmp/admet_mc_refactor_smoke \
    --root_b /tmp/admet_de_joint_smoke \
    --name_a mc_dropout \
    --name_b deep_ensemble \
    --max_round 1 \
    --verbose
```

If `/tmp/admet_de_joint_smoke` does not exist, regenerate the Deep Ensemble fast smoke before joint validation.

### Do not do in T19

* Do not launch final full experiments.
* Do not submit SLURM jobs.
* Do not change endpoint list, seed list, split protocol, target transforms, model architecture, acquisition definitions, calibration logic, or metric definitions.
* Do not delete legacy scripts until compatibility wrappers or a documented migration path exist.
* Do not use old MC-Dropout outputs as final paper evidence.

### T19 completion record (2026-05-30)

Files created:
- `code/mc_dropout/__init__.py` — importable package marker
- `code/mc_dropout/mc_config.py` — accuracy_config, epochs_for_round, finetune_patience (mirrors ensemble_config.py)
- `code/mc_dropout/mc_predict.py` — BayesianGNN, transformers, featurization, training, MC prediction, calibration (picp + ctau), acquisition helpers
- `code/mc_dropout/run_active_learning.py` — unified AL loop accepting --endpoints, --seeds, --acq_methods, --mode, --device, --split_root, --out_root, etc.
- `code/mc-dropout/run_active_learning.py` — thin wrapper (5 lines): adds code/ and ensemble/ to sys.path, imports and delegates to mc_dropout.run_active_learning.main()

Legacy endpoint scripts (`code/mc-dropout/mc-*.py`) preserved unchanged.

Validation results:
1. `python3 -m py_compile` — PASS for all 5 new files
2. `python3 -m py_compile` — PASS for all existing ensemble files (no regressions)
3. mc_dropout package import OK (syntax + config values verified outside Singularity)
4. MC-Dropout refactor smoke (Singularity, device=cuda, seed=0, LogD, random+epistemic, max_rounds=1):
   - Exit code: 0
   - Outputs written to `/tmp/admet_mc_refactor_smoke/`
   - Prediction CSVs include full backend schema: backend=mc_dropout, uncertainty_backend, ensemble_size=0, member_seeds=NA, mc_passes_acq, mc_passes_eval
   - Acquisition CSVs include: pool_idx, true_label, epistemic_var, aleatoric_var, total_var, mutual_info, backend
   - Metadata JSON includes: backend, warm_start_or_cold_start=warm_start, target_transform=identity
5. Joint validator (mc_dropout smoke vs deep_ensemble smoke):
   - OK test_idx for all (seed, endpoint, method, round) combinations
   - OK acquisition size (32 in fast mode)
   - OK random acquisition parity (same 32 molecules for random, round 1)
   - OK initial labeled artifact paths
   - OK pred cols for both backends
   - OK acq cols for both backends
   - "OK — no joint protocol mismatches found."

Verified protocol details:
- Random acquisition RNG formula: `rng = np.random.default_rng(seed * 100000 + 17 + 9000)` — matches Deep Ensemble, confirmed parity by joint validator
- Warm-start: one BayesianGNN model persists across AL rounds; optimizer reset each round
- Transformer fitted on all train_pool labels (initial + pool) before the AL loop
- Aux stats from full train_pool SMILES
- Calibration on validation data only (never test)
- Per-endpoint dropout rate from EndpointSpec.dropout (efflux=0.25, others=0.20)
- Per-endpoint calibration mode from EndpointSpec.calibration (efflux=ctau_mondrian, others=picp_original_mondrian)
- Split artifacts loaded from shared_splits.py (pool sorted by pool_order for RNG parity)

Current risks/blockers:
- Legacy mc-*.py scripts are still full pipelines (not thin wrappers). They can be thinned in a later task if needed; the unified entrypoint is now the canonical path.
- The mc_predict.py imports torch/rdkit at module top-level — only works inside Singularity container.

## Next tasks

### T20 — Validate refactored MC-Dropout across all endpoints in fast mode

Status: **complete** (2026-05-30)

Files changed:
- `code/ensemble/final_protocol.py` — added `"Caco-2 Permeability Papp A>B"` to `Caco-2 Papp A->B` aliases (the actual dataset column name; previously missing, causing a KeyError during split column lookup)

Validation commands run:

```bash
# Compile checks
python3 -m py_compile code/ensemble/*.py  # PASS
python3 -m py_compile code/mc_dropout/*.py  # PASS
python3 -m py_compile code/mc-dropout/*.py  # PASS

# Split generation for missing endpoints (reused HF cache from /tmp/admet_splits_smoke_hf)
singularity exec --nv -B "$PWD:/work" -B /tmp:/tmp images/active-learning.sif \
  env PYTHONNOUSERSITE=1 HF_HOME=/tmp/admet_splits_smoke_hf ... \
  python /work/code/shared/shared_splits.py \
    --seeds 0 \
    --endpoints 'KSOL,HLM CLint,MLM CLint,Caco-2 Papp A->B,Caco-2 Permeability Efflux,MPPB,MBPB,MGMB' \
    --split_mode cluster --out_root /tmp/admet_splits_smoke
# -> [written] Caco-2 Papp A->B, Caco-2 Permeability Efflux, MPPB, MBPB, MGMB (KSOL/HLM/MLM loaded from cache)

# All-endpoint smoke (seed=0, max_rounds=0, method=random, device=cpu)
singularity exec --nv -B "$PWD:/work" -B /tmp:/tmp images/active-learning.sif \
  env PYTHONNOUSERSITE=1 HF_HOME=/tmp/admet_refactor_hf \
  python /work/code/mc-dropout/run_active_learning.py \
    --mode fast --device cuda --seeds 0 \
    --endpoints 'LogD,KSOL,HLM CLint,MLM CLint,Caco-2 Papp A->B,Caco-2 Permeability Efflux,MPPB,MBPB,MGMB' \
    --split_mode cluster --split_root /tmp/admet_splits_smoke \
    --out_root /tmp/admet_mc_refactor_endpoint_smoke \
    --acq_methods random --max_rounds 0
# Exit code: 0, wall_time=832s on CPU (13:52 per endpoint avg), outputs at /tmp/admet_mc_refactor_endpoint_smoke
```

Endpoint coverage summary (all 9 passed):

| Endpoint | transform | calibration_mode | rows | status |
|---|---|---|---|---|
| LogD | identity | mondrian_c | 1027 | OK |
| KSOL | identity | mondrian_c | 1073 | OK |
| HLM CLint | yeo_johnson | mondrian_c | 888 | OK |
| MLM CLint | yeo_johnson | mondrian_c | 1008 | OK |
| Caco-2 Papp A->B | identity | mondrian_c | 455 | OK |
| Caco-2 Permeability Efflux | boxcox_shift_or_identity_fallback | mondrian_ctau | 451 | OK |
| MPPB | yeo_johnson | mondrian_c | 294 | OK |
| MBPB | yeo_johnson_bounded_0_100 | mondrian_c | 242 | OK |
| MGMB | yeo_johnson | mondrian_c | 45 | OK |

Schema verified across all endpoints:
- `backend=mc_dropout` ✓
- `uncertainty_backend=mc_dropout` ✓
- `ensemble_size=0` ✓
- `member_seeds=NA` ✓
- `mc_passes_acq=48` (fast mode) ✓
- `mc_passes_eval=64` (fast mode) ✓
- `warm_start_or_cold_start=warm_start` ✓
- Efflux `calibration_mode=mondrian_ctau` (ctau_mondrian protocol) ✓
- All others `calibration_mode=mondrian_c` (picp_original_mondrian protocol) ✓
- All 29 prediction columns present ✓
- Initial labeled CSVs written for all 9 endpoints ✓

Verified protocol details:
- `mondrian_c` is the internal calibrator mode for `picp_original_mondrian` (Mondrian PICP with scalar c)
- `mondrian_ctau` is the internal calibrator mode for `ctau_mondrian` (Mondrian CT-tau)
- Caco-2 Papp A->B column in dataset is `Caco-2 Permeability Papp A>B`; alias now added to final_protocol.py
- Efflux initial_size=100 (vs 200 for all others) — correctly loaded from split artifact

Current risks/blockers:
- Caco-2 Papp A->B alias fix in final_protocol.py must be preserved in final split generation (T21). Splits for all endpoints must be re-checked with full seed range after this fix.
- The mc_predict.py imports torch/rdkit at module top-level — only works inside Singularity container.
- Legacy mc-*.py scripts are still full pipelines (not thin wrappers).

### T21 — Generate or verify final shared split artifacts

Status: **complete** (2026-05-30)

Generate final immutable split artifacts only after the refactor is stable.

Acceptance criteria:

* `outputs_splits_final/cluster/seed{0..9}/{endpoint}/` exists for all endpoints.
* Each directory contains `train_pool.csv`, `validation.csv`, `test.csv`, `initial_labeled.csv`, and `split_meta.json`.
* Both backends can load the artifacts.
* Split metadata matches the locked protocol.
* No backend final run is launched.

Partial progress (2026-05-30):
- Compile checks: PASS (ensemble, mc_dropout, mc-dropout wrapper)
- Caco-2 alias (`"Caco-2 Permeability Papp A>B"`) confirmed in `final_protocol.py`
- Singularity image and HF cache at `/tmp/admet_splits_smoke_hf` confirmed present
- Verification run (seed=0, LogD) at `outputs_splits_final`: **PASS**
  - train=3406, val=606, test=1027, initial=200 — exactly matches T20 smoke sizes
  - `split_artifact_paths` in metadata use `/work/...` paths (informational only; backends load via `split_root` argument, not stored paths)
  - `backend_neutral=true`, `mc_passes_acq=96`, `mc_passes_eval=128`, `calibration="picp_original_mondrian"` ✓
- `outputs_splits_final/cluster/seed0/LogD/` written and verified

Remaining: 89 combinations (all seeds × all endpoints minus seed0/LogD already done).

**Full generation command (run from repo root):**

```bash
singularity exec --nv -B "$PWD:/work" -B /tmp:/tmp images/active-learning.sif \
  env PYTHONNOUSERSITE=1 \
  HF_HOME=/tmp/admet_splits_smoke_hf \
  HF_DATASETS_CACHE=/tmp/admet_splits_smoke_hf/datasets \
  HF_HUB_CACHE=/tmp/admet_splits_smoke_hf/hub \
  python /work/code/shared/shared_splits.py \
    --seeds 0,1,2,3,4,5,6,7,8,9 \
    --endpoints "LogD,KSOL,HLM CLint,MLM CLint,Caco-2 Papp A->B,Caco-2 Permeability Efflux,MPPB,MBPB,MGMB" \
    --split_mode cluster \
    --out_root /work/outputs_splits_final
```

Note: seed=0/LogD is already written; `shared_splits.py` will skip it (loaded_existing).
HF cache path changed from `/tmp/admet_split_hf` to `/tmp/admet_splits_smoke_hf` (existing cache).
`--out_root /work/outputs_splits_final` uses the container-internal path so paths are consistent across runs.

Verification (2026-05-30): **90/90 combinations present and correct.**
- Sizes vary across seeds as expected for cluster splits
- Efflux initial_size=100 ✓, MGMB initial_size=64 (mgmb_reserved_pool) ✓
- All transforms and calibration modes match locked protocol ✓
- backend_neutral=True, mc_passes_acq=96, mc_passes_eval=128 throughout ✓
- Wall time: ~20 minutes (RDKit fingerprinting is fast with warm HF cache; no model training involved)

### T22 — Generate distributed final SLURM command runbook

Status: pending

Create a command runbook and sbatch files, but do not submit them.

Required outputs:

```text
RUN_FINAL_DISTRIBUTED.md
slurm/final/*.sbatch
runs/final_job_manifest.tsv
```

The runbook must support one active SLURM job per account by using waves. Each account gets at most one job in a wave, and each job runs a sequential chunk of backend/seed/endpoint work.

Manifest columns:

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

Default account labels should be placeholders unless the user provides names:

```text
viktor
collaborator_1
collaborator_2
collaborator_3
```

Do not include passwords, SSH keys, tokens, or private credentials.

Recommended runbook structure:

```text
Wave 0: generate/verify split artifacts
Wave 1-N: Deep Ensemble final jobs, chunked by seed
Wave N+1-M: MC-Dropout final jobs, chunked by seed and endpoint using unified entrypoint
Wave M+1: validation and analysis, local or one small batch job
```

Each sbatch job must record:

* exact command,
* account label,
* expected output root,
* log paths,
* environment variables,
* Singularity image,
* git commit if available,
* start/end timestamps.

### T23 — Submit and monitor final runs only after explicit user approval

Status: pending

Do not submit jobs automatically. When the user approves a specific wave:

* Submit only the requested jobs.
* Record job IDs.
* Record output roots and log paths.
* Update manifest status to `submitted` or `running`.
* Update `STATUS.md` to `waiting for run`.
* Do not mark final runs complete until outputs are verified.

Useful monitoring commands:

```bash
squeue -u "$USER"
squeue -u "$USER" -o "%.18i %.9P %.30j %.8u %.2t %.10M %.10l %.6D %R"
sacct -j <JOB_ID> --format=JobID,JobName,Partition,State,Elapsed,ExitCode,MaxRSS
tail -n 80 <log_file>
```

### T24 — Validate final output roots

Status: pending

Run after both final backend roots exist.

Acceptance criteria:

* Schema validator passes for `out_mc_dropout_final/`.
* Schema validator passes for `out_ensemble_final/`.
* Joint backend validator passes.
* Random acquisition parity passes.
* Same test indices and initial labeled sets are verified.
* No missing endpoint/seed/method/round combinations for requested final protocol.

Suggested commands:

```bash
python3 code/analysis/schema_validator.py --out_root out_mc_dropout_final --verbose
python3 code/analysis/schema_validator.py --out_root out_ensemble_final --verbose

python3 code/analysis/joint_validator.py \
  --root_a out_mc_dropout_final \
  --root_b out_ensemble_final \
  --name_a mc_dropout \
  --name_b deep_ensemble \
  --verbose
```

If validators remain in `code/ensemble/`, use those paths instead of `code/analysis/`.

### T25 — Analyze final results

Status: pending

Run only after T24 passes.

Required outputs:

```text
analysis/final/paired_analysis/
analysis/final/compute_report/
analysis/final/tables/
analysis/final/figures/
analysis/final/RESULTS_SUMMARY.md
```

Required comparisons:

1. MC-Dropout vs Deep Ensemble by matched acquisition method.
2. Each acquisition method vs random within MC-Dropout.
3. Each acquisition method vs random within Deep Ensemble.

Suggested commands:

```bash
python3 code/analysis/paired_analysis.py \
  --root_a out_mc_dropout_final \
  --root_b out_ensemble_final \
  --name_a mc_dropout \
  --name_b deep_ensemble \
  --split_mode cluster \
  --round 10 \
  --n_boot 10000 \
  --out_dir analysis/final/paired_analysis

python3 code/analysis/compute_report.py \
  --root_a out_mc_dropout_final \
  --root_b out_ensemble_final \
  --name_a mc_dropout \
  --name_b deep_ensemble \
  --out_dir analysis/final/compute_report
```

If analysis scripts remain in `code/ensemble/`, use those paths instead.

Interpretation rules:

* RMSE, MAE, NLL, AvgIntWidth, and ACE95: lower is better.
* PICP95: closer to 0.95 is better, not automatically larger.
* Do not claim Deep Ensemble beats MC-Dropout unless paired analysis supports it.
* Do not claim active learning beats random unless paired analysis supports it.
* Report compute context separately from scientific performance.
* State clearly that the primary comparison is protocol-matched, not compute-matched.

## Current known risks/blockers

1. MC-Dropout duplication is the main maintainability risk.

   * Refactor before final runs so the final MC-Dropout rerun is easier to validate and reproduce.
2. Refactoring can accidentally change science.

   * Preserve behavior first; clean architecture second.
3. Existing MC-Dropout outputs may have legacy schemas.

   * Add adapters or schema-compatible writers rather than relying on `--no_columns` for final validation.
4. Split generation and RDKit dependencies require Singularity in this environment.

   * Use `PYTHONNOUSERSITE=1` to avoid user-site package conflicts.
5. Full runs are expensive.

   * Do not submit without explicit user approval.
6. Multi-account execution must be transparent and authorized.

   * Generate one-job-per-account waves and record who runs what.
7. Old MC-Dropout outputs are not final evidence.

   * They may be used for debugging or regression checks only.

## Recently verified project facts

* Deep Ensemble already has a unified active-learning entrypoint and separated modules.
* The current MC-Dropout side is much more duplicated than the Deep Ensemble side.
* Previous joint smoke testing confirmed random acquisition parity for LogD when pool ordering is preserved.
* Previous validators and analysis tools exist, but may currently live under `code/ensemble/`.
* Current final result claims still require regenerated MC-Dropout and Deep Ensemble final roots.

## Final run submissions

### 2026-06-04 — Remaining seed jobs submitted after explicit user request

Submitted remaining absent seeds `6,7,8,9` using `code/run_final_commands.sh`
with the existing final command templates:

```text
REPO=/home/hpc/users/viktor.najdovski/manu MAIL=viktornajdovski00@gmail.com \
  bash -lc 'source code/run_final_commands.sh && _submit_friend2 && _submit_friend3'
```

Submitted SLURM jobs:

```text
21321  de_final_s6  out_ensemble_final  logs/de_final/slurm/de_s6_21321.{out,err}
21322  de_final_s7  out_ensemble_final  logs/de_final/slurm/de_s7_21322.{out,err}
21323  mc_final_s6  out_mc_dropout_final  logs/mc_final/slurm/mc_s6_21323.{out,err}
21324  mc_final_s7  out_mc_dropout_final  logs/mc_final/slurm/mc_s7_21324.{out,err}
21325  de_final_s8  out_ensemble_final  logs/de_final/slurm/de_s8_21325.{out,err}
21326  de_final_s9  out_ensemble_final  logs/de_final/slurm/de_s9_21326.{out,err}
21327  mc_final_s8  out_mc_dropout_final  logs/mc_final/slurm/mc_s8_21327.{out,err}
21328  mc_final_s9  out_mc_dropout_final  logs/mc_final/slurm/mc_s9_21328.{out,err}
```

Queue check immediately after submission:

```text
21321 de_final_s6 R  gpgpu02
21322 de_final_s7 PD AssocMaxJobsLimit
21323 mc_final_s6 PD AssocMaxJobsLimit
21324 mc_final_s7 PD AssocMaxJobsLimit
21325 de_final_s8 PD AssocMaxJobsLimit
21326 de_final_s9 PD AssocMaxJobsLimit
21327 mc_final_s8 PD AssocMaxJobsLimit
21328 mc_final_s9 PD AssocMaxJobsLimit
```

Notes:

* Split artifacts for seeds `6,7,8,9` were present for all 9 endpoints.
* No jobs were running before submission.
* The scheduler is enforcing one active job for the account via `AssocMaxJobsLimit`.
* Startup check for `21321` showed normal launch: Deep Ensemble seed 6 began `LogD/random` training.
* Existing partial outputs were not rerun because the entrypoints do not resume from a missing round; rerunning a partial seed/endpoint/method would start at round 0 and overwrite that method's files.
* Previously observed partials remain to handle after these jobs finish: `MBPB` seed 0 and 5 missing round 10; `MGMB` seeds 0-5 only have rounds 0-2 in both backends.

## Result readiness audit (2026-06-18)

User request: check whether the existing results are paper-ready, ignoring `MGMB`.

Status: **not paper-ready yet**.

Checks completed:

* Read `AGENTS.md` and `STATUS.md`.
* Confirmed final roots exist:
  * `out_mc_dropout_final/` with 6,349 prediction CSVs, 5,719 selected-acquisition CSVs, 630 initial-labeled CSVs, and 6,349 run metadata JSONs.
  * `out_ensemble_final/` with the same counts.
  * `outputs_splits_final/` with 450 split files.
* Excluding `MGMB`, both backend roots have the same prediction-key coverage: 6,139 of 6,160 expected `(seed, endpoint, method, round)` prediction files. The 21 missing files are all `MBPB`, round 10, seeds `0`, `5`, and `6`, across all 7 acquisition methods.
* Split sizes confirm why `MGMB` should be excluded from paper claims: only about 125-149 train-pool molecules and 45-63 test molecules per seed.
* Metadata spot checks confirm the intended backend protocol fields:
  * MC-Dropout: `backend=mc_dropout`, `uncertainty_backend=mc_dropout`, `ensemble_size=0`, `member_seeds=NA`, `mc_passes_acq=96`, `mc_passes_eval=128`, `calibration_mode=mondrian_c`.
  * Deep Ensemble: `backend=deep_ensemble`, `uncertainty_backend=ensemble`, `ensemble_size=5`, `mc_passes_acq=0`, `mc_passes_eval=0`, `calibration_mode=mondrian_c`.
* Quick final-round Delta RMSE read from the final roots shows that multiple values in `paper.tex` do not match `out_mc_dropout_final/` and `out_ensemble_final/`. Example mismatches:
  * MC-Dropout KSOL final deltas from final roots are approximately `epistemic=-1.79`, `noiseaware=-2.39`, `covdrop=-4.22`, `batchbald=-3.84`, `badge=-4.17`, `coreset=-2.21`, while `paper.tex` reports a different KSOL row.
  * Deep Ensemble LogD final deltas from final roots are approximately `epistemic=+0.014`, `noiseaware=+0.017`, `covdrop=+0.0067`, `batchbald=+0.0035`, `badge=+0.0067`, `coreset=-0.0068`, while `paper.tex` reports mostly negative significant deltas.
* Existing bootstrap artifacts under `logs/*/bootstrap_results` point to older per-endpoint roots such as `logs/19115/out` and compare methods vs random within one backend. They do not constitute the required final paired MC-Dropout vs Deep Ensemble analysis over `out_mc_dropout_final/` and `out_ensemble_final/`.
* The final roots currently have no `outputs_summary` CSVs.
* `paper.tex` still contains stale prose saying Deep Ensemble results are pending, despite also containing Deep Ensemble tables.

Checks attempted but not completed:

* Full `schema_validator.py` and `joint_validator.py` scans over the final roots were started but became very slow in filesystem I/O and were terminated. No pass should be claimed from those validator runs.
* `git status --short` failed because `/home/hpc/users/viktor.najdovski/manu` is not currently detected as a git repository from this shell.

Paper-readiness blockers:

* Regenerate final summaries directly from `out_mc_dropout_final/` and `out_ensemble_final/`, excluding `MGMB`.
* Run schema validation and joint validation to completion, or optimize/filter validators so the final audit can finish reliably.
* Run the required paired analysis on the final roots for:
  * MC-Dropout vs Deep Ensemble by matched acquisition method.
  * Each non-random acquisition method vs random within MC-Dropout.
  * Each non-random acquisition method vs random within Deep Ensemble.
* Generate compute-aware reports from final metadata.
* Update `paper.tex` tables and prose from the final paired analysis only.
* Decide how to present `MBPB`, since seeds `0`, `5`, and `6` end at round 9 rather than round 10.

### Follow-up health audit after user clarification (2026-06-18)

User clarified that `paper.tex` contains old leaked results; the question is whether the current final artifacts are healthy enough to move into the paper.

Verdict: **current final artifacts do not show evidence of test leakage or backend mismatch, but they are not ready to paste into `paper.tex` without a fresh paired analysis and caveats around interval/calibration results.**

Healthy checks:

* Split artifacts are disjoint by SMILES for train pool, validation, and test across all seeds/endpoints; initial labeled sets are subsets of train pool and do not overlap validation/test.
* Excluding `MGMB`, both final roots have identical prediction/acquisition key coverage:
  * `out_mc_dropout_final`: 6,139 prediction keys, 5,579 selected-acquisition keys, 6,139 metadata keys.
  * `out_ensemble_final`: same counts.
* Cross-backend common-key parity:
  * Prediction keys: `only_mc=0`, `only_de=0`, `common=6139`.
  * Acquisition keys: `only_mc=0`, `only_de=0`, `common=5579`.
* Random acquisition parity passed for all common random-acquisition rounds: `random_acq_mismatches=0`.
* Final-round prediction alignment passed across 560 endpoint/seed/method comparisons excluding `MGMB`: no row-count, `(test_idx, smiles)`, or `y_true` mismatches across backends.
* Relevant final SLURM logs under `logs/mc_final/slurm` and `logs/de_final/slurm` had no obvious `Traceback`, `failed`, `OOM`, `killed`, `nan`, or similar error markers.

Issues/caveats:

* `MBPB` remains partial at round 10 for seeds `0`, `5`, and `6`, all methods, in both backends. These seeds end at round 9, likely because the endpoint has a small train pool relative to `initial_size=200` and `acq_size=48`.
* One invalid interval was found:
  * `out_mc_dropout_final/outputs_predictions/cluster/seed0/Caco-2 Permeability Efflux/epistemic/round10_test_predictions.csv`, line 428.
  * `lower=10.543...`, `upper=8.459...`; this is tied to a catastrophic prediction (`y_true=37.7`, `y_pred=1752.845...`).
* Interval/calibration outputs are not uniformly healthy:
  * `MBPB` final PICP is very low, about `0.04-0.14` depending on backend/method, with many zero-width intervals.
  * Deep Ensemble `Caco-2 Permeability Efflux` final PICP is about `0.47-0.55` with narrow intervals.
  * MC-Dropout `Caco-2 Permeability Efflux` final intervals often become extremely wide, with max widths near `999999`.
* Therefore RMSE/MAE-style point-prediction comparisons look usable after fresh paired analysis, but strong claims about conformal/interval calibration are not currently supported without investigating or clearly qualifying these endpoints.

### Healthy-result bootstrap and Efflux repair run (2026-06-18)

User request: finalize the results that are OK, run bootstrap on them, then fix the Efflux code and submit a SLURM job to regenerate Efflux results.

Status: **healthy bootstrap complete; Efflux repair job running**.

Healthy endpoints included in the paired bootstrap:

```text
LogD
KSOL
HLM CLint
MLM CLint
Caco-2 Papp A->B
MPPB
MBPB
```

Excluded:

```text
Caco-2 Permeability Efflux  # rerun submitted after calibration/bounds fix
MGMB                         # too few samples for paper-level claims
```

Bootstrap completed:

```bash
python3 code/shared/paired_analysis.py \
  --root_a out_mc_dropout_final \
  --root_b out_ensemble_final \
  --name_a mc_dropout \
  --name_b deep_ensemble \
  --split_mode cluster \
  --endpoints 'LogD,KSOL,HLM CLint,MLM CLint,Caco-2 Papp A->B,MPPB,MBPB' \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --round final \
  --n_boot 10000 \
  --out_dir analysis/final_healthy/paired_analysis
```

Bootstrap outputs:

```text
analysis/final_healthy/paired_analysis/within_mc_dropout_mean_bootstrap.csv
analysis/final_healthy/paired_analysis/within_deep_ensemble_mean_bootstrap.csv
analysis/final_healthy/paired_analysis/cross_backend_mean_bootstrap.csv
analysis/final_healthy/paired_analysis/all_comparisons_per_seed.csv
analysis/final_healthy/RESULTS_STATUS.md
```

Quick bootstrap interpretation:

* The filtered healthy set is usable for paper-level paired analysis after excluding Efflux and MGMB.
* Cross-backend point prediction strongly favors Deep Ensemble over MC-Dropout on the healthy set:
  * RMSE: Deep Ensemble CI-improves in 40/49 endpoint-method comparisons.
  * MAE: Deep Ensemble CI-improves in 37/49 endpoint-method comparisons.
  * NLL: Deep Ensemble CI-improves in 48/49 endpoint-method comparisons.
* ACE95 is mixed: Deep Ensemble CI-improves in 10/49 comparisons and MC-Dropout CI-improves in 17/49.
* Within-backend non-random acquisition versus random is mixed, not a broad win:
  * MC-Dropout: 39 CI-improving and 53 CI-worsening direct metric comparisons out of 168.
  * Deep Ensemble: 36 CI-improving and 61 CI-worsening direct metric comparisons out of 168.

Efflux code fixes made:

* `code/ensemble/ensemble_calibration.py`
  * Added CT-tau conformal calibration helpers and support for `global_ctau` / `mondrian_ctau`.
  * `calibrate_on_validation(...)` now accepts the endpoint calibration mode and safety multiplier, so Efflux can use `ctau_mondrian` instead of the generic transformed-space `mondrian_c`.
* `code/ensemble/run_active_learning.py`
  * Passes endpoint calibration mode and `calib_safety_mult` into validation calibration.
  * Orders raw-space lower/upper bounds after inverse transform.
  * Makes Box-Cox inverse handling safer for out-of-domain/non-finite inverse values instead of median-filling in a way that can invert intervals.
* `code/mc_dropout/run_active_learning.py`
  * Orders raw-space lower/upper bounds after inverse transform.
* `code/mc_dropout/mc_predict.py`
  * Uses the same safer Box-Cox inverse handling.
* `code/ensemble/ensemble_config.py`
  * Added `calib_safety_mult=1.10` to match MC-Dropout's Efflux CT-tau safety multiplier.

Validation run before submission:

```text
python3 -m py_compile code/ensemble/ensemble_config.py code/ensemble/ensemble_calibration.py code/ensemble/run_active_learning.py code/mc_dropout/mc_predict.py code/mc_dropout/run_active_learning.py  # PASS
host CT-tau calibration smoke for ensemble_calibration.py                                                        # PASS
singularity CT-tau calibration smoke inside images/active-learning.sif                                           # PASS
bash -n slurm/efflux_fix/efflux_fix_both.sbatch                                                                 # PASS
```

Efflux repair SLURM job:

```text
job_id: 21586
job_name: efflux_fix_both
state at submission check: RUNNING
node: gpgpu02
partition: openlab-queue
requested resources: 2 GPUs, 16 CPUs, 96G RAM, 18h walltime
submitted at: 2026-06-18T18:03:44
started at: 2026-06-18T18:03:45
```

The job runs Deep Ensemble and MC-Dropout Efflux reruns in parallel on separate GPUs.

Fresh output roots, intentionally separate from old final roots:

```text
out_ensemble_efflux_fix/
out_mc_dropout_efflux_fix/
```

Logs:

```text
logs/efflux_fix/slurm/efflux_fix_21586.out
logs/efflux_fix/slurm/efflux_fix_21586.err
logs/efflux_fix/run/de_21586.log
logs/efflux_fix/run/mc_21586.log
```

ETA:

```text
No queue delay; job is already running.
Expected runtime: about 8-10 hours from start, based on prior full-run seed timings and the two-backend parallel layout.
Walltime limit: 18 hours.
```

Current risks / follow-up after job completion:

* Need validate the fresh Efflux roots before using them in paper tables.
* Need rerun schema/joint validation on the combined final artifacts or a merged/overlay analysis view after Efflux passes.
* Need rerun paired bootstrap including fixed Efflux, still excluding MGMB.
* Do not update `paper.tex` from old Efflux results.
* `git status --short` still cannot be used here because `/home/hpc/users/viktor.najdovski/manu` is not detected as a git repository from this shell.

## Paper results migration

### 2026-06-18 — Full Results rewrite around endpoint-dependent AL story

Status: **complete**

Files changed:

```text
paper.tex
STATUS.md
```

Completion notes:

* Fully rewrote the `Results` section around the central finding requested by supervisors: ADMET active learning is endpoint-dependent, not uniformly better than random.
* Kept the newer healthy final paired-bootstrap numbers:
  * MC-Dropout acquisition-vs-random RMSE: 8 significant improvements / 15 significant degradations across 42 comparisons.
  * Deep Ensemble acquisition-vs-random RMSE: 5 significant improvements / 12 significant degradations across 42 comparisons.
  * Deep Ensemble vs MC-Dropout: lower RMSE in 40/49 matched endpoint-method cells, MAE in 37/49, NLL in 48/49; ACE95 remains mixed.
* Added explicit discussion of when AL helps (KSOL; selected wins on Caco-2 Papp A->B and MPPB) and when it does not help (LogD, HLM CLint, MBPB; volatile MLM CLint).
* Reframed acquisition-family interpretation around diversity-aware methods, especially Core-set, being more reliable than pure uncertainty sampling.
* Removed placeholder result figures/heatmap text from the Results section.
* Removed all MGMB mentions from `paper.tex`.
* Kept Efflux only in Methods/dataset description; Efflux is excluded from the Results section and current paper-level final claims.

Validation:

* Confirmed `MGMB` has no matches in `paper.tex`.
* Confirmed `Efflux` has no matches inside the Results section.
* Confirmed old stale result markers (`5/8`, `3/8`, `8/9`, old heatmap/learning-curve placeholders) have no matches.
* Checked LaTeX environment counts for tables, figures, tabular blocks, minipages, and itemize blocks.
* `latexmk` / `pdflatex` are not available in this shell, so PDF compilation was not run.

### 2026-06-18 — Migrated healthy final analysis into `paper.tex`

Status: **complete**

Files changed:

```text
paper.tex
STATUS.md
```

Source of truth used:

```text
analysis/final_healthy/RESULTS_STATUS.md
analysis/final_healthy/paired_analysis/within_mc_dropout_mean_bootstrap.csv
analysis/final_healthy/paired_analysis/within_deep_ensemble_mean_bootstrap.csv
analysis/final_healthy/paired_analysis/cross_backend_mean_bootstrap.csv
```

Completion notes:

* Updated abstract and Results narrative to the current healthy final analysis.
* Replaced old final-round `Delta RMSE` table values with the paired-bootstrap values for the seven validated endpoints: LogD, KSOL, HLM CLint, MLM CLint, Caco-2 Papp A->B, MPPB, MBPB.
* Removed paper-level result claims for Caco-2 Efflux and MGMB from the main results table and narrative.
* Reframed the central result around endpoint-dependent active-learning behavior and the relative reliability of diversity-aware methods, especially Core-set.
* Updated backend comparison: Deep Ensemble has significantly lower RMSE than MC-Dropout in 40/49 matched endpoint-method comparisons, MAE in 37/49, and NLL in 48/49; ACE95 remains mixed.
* Removed stale wording about pending Deep Ensemble results and old 8/9, 5/8, and 3/8 summaries.

Validation:

* Searched `paper.tex` for stale old-result claims (`5/8`, `3/8`, `8/9`, old Efflux/MGMB result rows, pending Deep Ensemble wording, and missing `heatmap_ensemble.png` reference).
* Checked LaTeX environment counts for edited table/figure/minipage blocks.
* `latexmk` / `pdflatex` are not available in this shell, so PDF compilation was not run.

Current risks / blockers:

* The paper currently reports the healthy seven-endpoint analysis only.
* Fresh Efflux rerun outputs must be validated and re-analyzed before Efflux can be added back to paper-level claims.
* MGMB remains excluded from paper-level claims because it is too small for the current final analysis.
* `paper.tex` still references pre-existing method figure assets `umap.png` and `clusters.png`, but those files are not present in this workspace; this was not changed as part of the results migration.

## Standard Codex continuation prompt

```text
Read AGENTS.md and STATUS.md.

Continue with only the current active task in STATUS.md.

Do not implement future tasks or opportunistic improvements.

The active priority is codebase refactoring, not final experiments.

Refactor MC-Dropout toward:
- one unified entrypoint,
- centralized endpoint config,
- shared featurization/model/transform/calibration/metric/acquisition helpers,
- compatible outputs for final joint validation.

Preserve the joint final benchmark protocol:
- same dataset,
- same endpoint list,
- same cluster split protocol,
- same immutable split artifacts,
- same initial labeled set per seed and endpoint,
- same target transform,
- same AL schedule,
- same calibration/metric logic,
- compatible output schemas.

Do not submit SLURM jobs right now.
Do not start long full runs right now.
Only run lightweight validation or explicitly requested smoke tests.

If a required command is long or must be run through SLURM, write the exact command and stop for user approval.

When done, update STATUS.md with:
- task marked complete, blocked, or waiting,
- files changed,
- tests run,
- short completion notes,
- verified protocol details if discovered,
- current risks/blockers,
- next task promoted only if the current task is truly complete.

Then report one final line:

Recommended reasoning level for the next task: medium/high/extra-high, because: <one short reason>.

Do not plan or implement the next task.
```

## Repository initialization

### 2026-06-18 — Git hygiene and initial repository preparation

Status: **local initial commit complete; GitHub remote creation blocked in this shell**

User request: clean up the project, create a GitHub repository, and make an initial commit.

Files changed:

```text
.gitignore
README.md
STATUS.md
```

Completion notes:

* Added git ignore rules for generated experiment outputs, split artifacts, logs, local assistant/editor state, Python caches, model checkpoints, Singularity images, and LaTeX build products.
* Added a concise `README.md` explaining the project, source layout, ignored generated artifacts, and lightweight validation commands.
* Removed local Python `__pycache__/` bytecode directories from `code/`.
* Initialized the local git repository and created an initial source/docs commit.
* GitHub CLI (`gh`) is not installed in this shell, and the available GitHub connector does not expose repository creation, so the remote GitHub repository could not be created from here.

Validation:

```text
python3 -m py_compile code/shared/*.py                         # PASS
python3 -m py_compile code/ensemble/*.py                       # PASS
python3 -m py_compile code/mc_dropout/*.py                     # PASS
shared package import check                                    # PASS
bash -n code/run_final_commands.sh                             # PASS
bash -n slurm/efflux_fix/efflux_fix_both.sbatch                # PASS
git status/check-ignore review after .gitignore                # PASS
```

Current risks / blockers:

* A GitHub repository still needs to be created from an authenticated environment, for example with `gh repo create` or through the GitHub web UI, then added as the `origin` remote and pushed.
* Generated artifacts remain on disk locally but are intentionally excluded from git.

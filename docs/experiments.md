# Experiment and reproduction guide

Run commands from the repository root. Monte Carlo Dropout and Deep Ensemble
use the runtime in `containers/active-learning.def`. The commands below that
read raw runs need the corresponding HPC outputs. Use a fresh destination
when rerunning an analysis.

## Eight-endpoint GNN benchmark

- Runner entry points are `code/mc_dropout/run_active_learning.py` and
  `code/ensemble/run_active_learning.py`. Both read `outputs_splits_final/`.
- `code/run_final_commands.sh` is a sourceable HPC helper. Run it with Bash to
  see commands and path overrides. Sourcing defines functions.
- The manuscript results come from `out_mc_dropout_paper_ready/` and
  `out_ensemble_paper_ready/`. The matched MBPB results use round 9 for seeds
  0, 5, and 6, and round 10 for the other seeds. The published Efflux results
  use the 200-label runs with the corrected MC Dropout setting.
- [Published results](../analysis/final_paper_ready/) contain paired inference,
  actionability and compute diagnostics, and supplement tables. The fixed-data
  RF baseline is reproduced by `code/classical_baseline/run_fixed_data_rf.py`.
  It fits a forest to the final labeled set from matched random acquisition.
- Validate each backend with `schema_validator.py --out_root ROOT` and the pair
  with `joint_validator.py --root_a MC_ROOT --root_b ENSEMBLE_ROOT --max_round 10`
  under `code/shared/`. The same directory contains `paired_analysis.py`,
  `actionability_analysis.py`, `compute_report.py`, and
  `make_supplementary_artifacts.py`. The supplement generator writes a full
  asset set. Copy the figures and tables used by the paper after reviewing them.

### Training-pool characteristics

Run `python code/shared/endpoint_characteristics.py` in the project container
to reproduce the [endpoint-characteristics analysis](../analysis/endpoint_characteristics/).
The script reads the 80 locked cluster training pools and the published
paired final-RMSE table. It uses chiral ECFP4 fingerprints to calculate
mean pairwise distance and median fifth-neighbor similarity. For local
activity variation it divides the mean absolute difference in target
midranks along five-nearest-neighbor edges by the corresponding mean
across all distinct pairs. This gives all endpoints a common rank scale
and accommodates skew and ties.

Ten label-independent subsamples of 600 molecules per pool equalize the
sample sizes, with the pool used directly when it has exactly 600 rows.
The analysis averages draws within each seed and takes the median across
seeds. It relates these characteristics to the paired percentage change
in final test RMSE versus random, checking the available labeled budget
and final common round for each seed. The summaries give each policy and
backend equal weight. Spearman correlations across the eight endpoints
and their leave-one-endpoint-out ranges are descriptive.

## RF acquisition backend

The [RF requirements](../code/classical_baseline/requirements.txt) support the
runner. The original snapshots used NumPy 1.26.4, pandas 2.1.4, scikit-learn
1.7.2, and RDKit 2023.09.6 in the collaborators' environment. Record package
versions when reproducing results.

- Arm A writes `out_rf_al/` and fits the transform on the full training pool to
  match the locked GNN runs. Arm B writes `out_rf_al_initlabel/` and fits on the
  initial labels for HLM CLint, MLM CLint, Efflux, MPPB, and MBPB. Both arms
  reuse the target-stratified starts. The RF-only policy `coreset_weighted` is
  reported separately from methods shared with GNNs.
- Run `bash code/classical_baseline/run_rf_local.sh` with `RF_PYTHON` set to the
  environment's executable. `RF_RUN_ROOT` defaults to the checkout and
  `SPLIT_ROOT` to its locked splits. Use `WORKERS`, `THREADS`, `SEEDS`, `METHODS`,
  and `ARMS` to select a run. Use a fresh output root for experiments with
  changed parameters. For a cluster run, submit `run_rf_slurm.sbatch` from the
  repository root with the same variables. The CPU nodes need their own working
  Python environment. The launcher writes per-shard logs to
  `$RF_RUN_ROOT/logs_rf/` and can resume completed trajectories.
- `verify_rf_random_match.py --mode compare --ordered --rf_root RF_ROOT` checks
  RF selections against the locked GNN runs. `rf_al_analysis.py --rf_root RF_ROOT
  --mc_root MC_ROOT --ens_root ENSEMBLE_ROOT --out_dir DEST` builds learning
  curves, matched random predictor contrasts, within-RF acquisition results,
  ranking summaries, and calibration diagnostics. Compare non-random methods
  within backend when interpreting effects.
- `rf_transform_fit_contrast.py --out_base RF_RUN_ROOT --out_dir DEST` compares
  the fit scopes under matched starts. Outputs are in
  [RF acquisition analysis](../analysis/rf_active_learning/) and
  [RF transform analysis](../analysis/rf_transform_fit_contrast/).

## GNN sensitivity studies

### Prospective labeling protocol

The prospective simulation preserves the original strict-cluster train,
validation, and test partitions. For each endpoint and seed it samples
200 starting molecules uniformly without labels. For endpoints other than
Efflux, it uses Yeo–Johnson when the absolute adjusted sample skewness of
the initial labels exceeds 1 and identity otherwise. MBPB uses the existing
bounded Yeo–Johnson inverse when selected. Efflux uses Box–Cox by assay
definition with its power fit on the initial labels and the verified
validation-supported tangent for point evaluation. Transform parameters
are fixed throughout a trajectory. Test labels enter outcome evaluation.
Interval calibration and fitting use the established backend protocols.

The grid evaluates the eight manuscript endpoints, ten matched seeds, both
GNN backends, and all seven policies (1,120 trajectories). It runs in
`out_prospective/` using `outputs_splits_prospective/uniform_random/`.
Each 20-hour array task runs the eight endpoints for one backend and seed.
Validated cells are published separately, so recovery resumes at the first
unfinished endpoint. The feeder queues waves of at most four tasks with a
one-job throttle. It records array IDs in `runs/prospective_job_history.jsonl`
and submits CPU analysis after all validated cells are available.

The first GPU array is `4757`. Check the journal above and
`logs/prospective/feeder.log` for later waves. The preparation command is:

```bash
python code/shared/make_initialization_ablation_splits.py \
  --source_root outputs_splits_final --out_base outputs_splits_prospective \
  --regimes uniform_random \
  --endpoints 'LogD,KSOL,HLM CLint,MLM CLint,Caco-2 Papp A->B,Caco-2 Permeability Efflux,MPPB,MBPB'
```

The primary outcomes are seed-paired final-common-round RMSE effects
relative to random, and prospective-minus-locked changes in those effects.
Each backend and contrast has a separate Benjamini–Hochberg family of 48
two-sided exact sign-flip tests. Nominal intervals resample ten seeds.
The locked Efflux point predictions are also replayed under the same tangent
rule, retaining the original full-pool power fit. The output records both
the tangent-inverse and published-inverse locked effects. An interaction
represents the joint change in starting-label selection and transform protocol.

### Chemical similarity

KSOL, HLM CLint, and Efflux use random, whole Bemis–Murcko scaffold, and strict
cluster splits, ten seeds, both GNN backends, and random, epistemic, and Core-set
acquisition. Initial sets contain 200 uniformly selected molecules. Fit
parameters come from the initial labels. The split generator is
`code/shared/make_similarity_splits.py`. The canonical splits are under
`outputs_splits_similarity/`, and the SLURM cell mapping is in
`slurm/similarity/run_cell.sbatch`. Submit bounded task ranges according to
the site's current limits. To validate and analyze completed raw runs:

```bash
python code/shared/validate_similarity_runs.py --run_root out_similarity
python code/shared/similarity_analysis.py --run_root out_similarity --out_dir analysis/local_similarity
```

The 180 cells finished in job 3861 and recovery jobs 4076, 4101, 4133, and 4293.
All 36 primary split interaction tests remained above the adjusted threshold
(minimum q = 0.650). One random-split MC Dropout Efflux prediction hit the
inverse-transform cap and dominates that cell's mean. See the
[similarity results](../analysis/similarity_study/) and supplement for details.

### Efflux inverse-transform sensitivity

The shifted Box–Cox fit has a finite upper boundary on the transformed
scale when its fitted power is negative. The archived random-split MC
Dropout prediction for seed 3, random acquisition, round 6 crosses that
boundary. The legacy inverse maps it to the numerical cap of one million.

The sensitivity analysis re-evaluates all saved Efflux point predictions
on the same splits, models, seeds, rounds, and acquired molecules. For each
split and seed, it retains the Box–Cox fit from the 200 initial labels. The
inverse follows the Box–Cox curve through the largest ratio observed in
those initial labels or the validation set. Above that point it follows
the tangent in transformed coordinates. The same rule applies to every
backend and acquisition policy. The rule also respects the nonnegative
range of the ratio. No test outcome is used to set it. This isolates the
effect of the inverse on point-error comparisons. Interval calibration and
the fitted predictions on the transformed scale are a separate question.

\`\`\`bash
python code/shared/validate_similarity_runs.py --endpoints 'Caco-2 Permeability Efflux'
python code/shared/efflux_inverse_sensitivity.py --out-dir analysis/local_similarity/efflux_inverse
\`\`\`

The replay verifies the archived transformed labels, inverse predictions,
and original Efflux metrics. It then recomputes the original inference
families using the replayed Efflux metrics and the published KSOL and HLM
CLint metrics. The CPU replay verified 30 matched split–seed pairs and 1,980
backend–policy–round evaluations. The capped prediction fell from 1,000,000 to
238.91, and its round RMSE from 48,112.24 to 14.25. The three adjusted
within-split findings persisted. No primary split interaction passed
adjustment (minimum q = 0.793 after replay). The
[analysis snapshot](../analysis/efflux_inverse_sensitivity/) records the
inverse parameters, capped prediction, and primary comparisons.

### Transform fitting and initialization

HLM CLint and Efflux use identical cluster partitions across three arms. The
original arm uses the target-stratified start and full-pool fit. The 40 new
cells in SLURM array 4600 keep that start and fit to the initial labels. The
third arm uses the completed similarity-study cluster runs with a uniform
start and fits to its initial labels. Transform families remain fixed. The
first contrast isolates fit scope. The second changes the initial set and its
fitted transform together.

The launcher is `slurm/transform_fit_sensitivity/run_group.sbatch`. The
validator and analysis run together via
`code/shared/transform_fit_sensitivity_analysis.py`. Its
[analysis snapshot](../analysis/transform_fit_sensitivity/) contains 7,920
curve rows and 96 tests. The primary outcome is the seed-paired change in
acquisition-versus-random mean RMSE over rounds 1–10. No primary contrast
survived BH correction across the 16 tests (minimum q = 0.453). The manuscript
and supplement give the interpretation and intervals.

### Incomplete initialization ablation

The separate three-endpoint ablation was designed to compare target-stratified,
uniform, and ECFP/Tanimoto k-center starts with the original transform fit
protocol. Code is in `make_initialization_ablation_splits.py` and
`initialization_ablation_analysis.py` under `code/shared/`, with job mapping in
`slurm/initialization_ablation/run_chunk.sbatch`. Array 23264 completed 29 of 30
uniform MC Dropout cells. Seed 8 KSOL needs recovery and the dependent arms
23265–23267 did not run. The earlier cancelled run is isolated on HPC.

### Focused GNN architecture ablation

This study assesses three representation components and the heteroscedastic
head for MC Dropout on KSOL and HLM CLint. The five model variants are full
fusion with two heads, graph only, fingerprint only, descriptors only, and
full fusion with a single mean head trained with MSE. The fingerprint and
descriptor models use the same two-layer prediction head and dropout, with
only the selected normalized inputs. The single-head comparison changes
both the variance head and the training loss. Use it to assess that modeling
choice under random and epistemic acquisition.

- The strict cluster partitions and uniform 200-molecule starts come from
  the completed similarity study. Any fitted transform parameters use only
  the initial labels. All variants use seeds 0–4, 48 molecules per round,
  ten rounds, and the same warm-start schedule.
- Compare original-unit mean test RMSE over rounds 1–10. For each seed, form
  the epistemic-minus-random difference and compare it to the fused model
  under the same seed. Report the individual seed differences and their
  descriptive spread. Five seeds and two endpoints give limited inferential
  resolution. Plot the original-unit train, validation, and test RMSE at
  each round to show the generalization gap.
- `slurm/architecture_ablation/run_seed.sbatch` submits five groups,
  sequentially throttled to one GPU. Each group runs ten endpoint–variant
  cells for one seed. Output is under `out_architecture_ablation/`. Each
  cell includes two method trajectories and per-round architecture metadata.

Array 4678 was submitted after a CPU smoke check of all five variants and
both acquisition policies. The architecture comparison is separate from
the older staged initialization ablation. On December 21, array task 4678_1
was requeued into a held state after completing its KSOL fusion cell.
Recovery task 4717_1 depends on the other outstanding tasks from array 4678.
With `ARCH_RESUME=1`, the launcher skips complete cells and archives any
interrupted cell under `out_architecture_ablation_interrupted/` before rerunning
it. The superseded held task was cancelled after the recovery was accepted.

On December 21, 2026, recovery task 4717_1 finished and CPU job 4725
validated all 1,100 round records across 100 trajectories. The job
summarized 50 paired effects and logged to
`logs/architecture_ablation/validate_gnn_ablation_4725.out`. The checked-in
CSV snapshots contain the per-seed effects, round curves, and descriptive
summary. To rerun the analysis from the repository root:

```bash
singularity exec -B "$PWD:/work" --pwd /work images/active-learning.sif \
  env PYTHONNOUSERSITE=1 MPLBACKEND=Agg python code/shared/architecture_ablation_analysis.py
```

It checks the locked test and starting sets, the label budget, selections and
labels against the original acquisition pool, exact replay of random batches,
and saved test RMSE against the predictions. It also refits the target
transform on the locked initial labels and checks the transformed test
targets saved at each round. It writes the per-seed effects, the descriptive
effects table with model parameter counts, and train, validation, and test
figures for each acquisition method under `analysis/architecture_ablation/`.
A negative acquisition effect favors epistemic selection. The change column
subtracts the fusion model's matched effect and the seed range describes the
spread of those changes. The range is descriptive and the figures use
matching RMSE scales across data partitions and acquisition methods within
each endpoint.

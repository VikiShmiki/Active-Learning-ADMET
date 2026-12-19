# Targeted transform-fit sensitivity study

Authorized by the user on 2026-12-17 as a small targeted run addressing the
reviewers' target-transformation and initialization concerns.

## Question and fixed design

Does fitting the target transform on labels not yet acquired materially change
the acquisition-versus-random effect on the two transformed endpoints HLM
CLint (Yeo--Johnson) and Caco-2 Permeability Efflux (Box--Cox)? The fixed
transform family is held constant in this experiment, so it tests the *fit
scope*, not whether endpoint-wide family selection was test-blind.

- Strict-cluster train/validation/test partition: exactly the locked
  `outputs_splits_final/cluster/` membership, checked against the completed
  similarity-study cluster artifacts for all 20 endpoint/seed pairs.
- Seeds: 0--9; both MC Dropout and five-member Deep Ensemble; Random,
  Epistemic Top-k, and Core-set; initial set 200, ten rounds of 48 molecules.
- New middle arm: reuse the locked target-stratified initial 200 molecules but
  fit transform parameters on those 200 labels only. The new run contains
  2 endpoints x 2 backends x 10 seeds = 40 cells, each with three methods.
- Existing comparison arms: the original eight-endpoint benchmark uses the
  same initial molecules but fits on all train-pool labels; the completed
  Task 10 cluster arm selects 200 initial molecules uniformly without target
  labels and also fits the transform on those initial labels.
- All new outputs are isolated under
  `out_transform_fit_sensitivity/target_stratified_initial_fit/`. No locked
  split or paper-ready output root is modified.

## Prespecified interpretation

For each endpoint, backend, seed, and method, compute test RMSE and MAE in
original units at rounds 0--10 from saved, aligned prediction files. The
primary per-seed outcome is mean RMSE over rounds 1--10. Calculate the
method-minus-matched-random effect *within each arm*; negative favors the
method. The two primary paired contrasts of this effect are:

1. New middle arm minus original arm: isolates transform *fit scope* while
   keeping the split and target-stratified initial molecules fixed.
2. Uniform-initial Task 10 cluster arm minus new middle arm: measures the
   effect of changing the initial-set workflow under initial-label-only
   fitting. The fitted transform parameters also change with those initial
   labels, so this contrast does not isolate molecule selection alone.

The uniform arm minus original arm is a total-workflow contrast and is
secondary. Final-round RMSE and MAE are secondary. Use ten paired seeds as
the experimental units, 10,000 seed-bootstrap resamples for 95% intervals,
exact two-sided sign-flip p-values, and BH correction across the 16 primary
RMSE learning-curve contrasts (two endpoints x two backends x two methods x
two contrasts). Apply separate families to secondary outcomes. Report every
seed effect, full learning curves, and any inverse-transform capped
predictions; do not discard a seed post hoc.

This is a targeted sensitivity study, not a replacement for the eight-endpoint
benchmark. It leaves endpoint-wide transform-family selection and the other
five paper endpoints unresolved. Cross-backend Core-set implementation
differences remain; interpret Core-set contrasts *within* a backend.

## Run and validation

`slurm/transform_fit_sensitivity/run_group.sbatch` has five array tasks
throttled to one active task. Each task runs two seeds x two endpoints x two
backends (eight sequential cells), with a 24-hour limit. This is within the
site's five-array-task submission cap. Every cell refuses a nonempty output
root. After completion, validate schema, rounds, target-transform fit-scope
metadata, test-set alignment, and paired random acquisition before analysis.
The analysis entrypoint performs those validations before calculating effects:

```bash
singularity exec -B "$PWD:/work" images/active-learning.sif \
  env PYTHONNOUSERSITE=1 python \
  /work/code/shared/transform_fit_sensitivity_analysis.py \
  --repo /work --out_dir /work/analysis/transform_fit_sensitivity
```

SLURM array 4600 completed all five groups on December 18, 2026. The new
40 cells passed validation, and the three protocols yielded 7,920 curve
rows and 96 tests. None of the 16 primary contrasts survived BH adjustment
(minimum q = 0.453). No secondary contrast survived adjustment in its
family. No test point prediction reached the inverse-transform cap in
these cluster runs.

The manuscript and supplement report the study. The [analysis snapshot](analysis/transform_fit_sensitivity/)
contains the per-round metrics, per-seed effects, paired estimates and
intervals, cap audit, and analysis configuration.

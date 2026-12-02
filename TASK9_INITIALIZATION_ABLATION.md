# Task 9: Initialization Ablation — Simple Explanation

## Why are we doing this?

The original benchmark starts active learning with 200 molecules chosen using
their known target values. The values are divided into 12 ranges, and molecules
are selected across those ranges.

This creates a balanced starting set, but it would not be possible in a real
prospective experiment because the target values would not yet be known.

Task 9 asks:

> Does active learning behave differently when the first 200 molecules are
> selected without using target values?

## The three starting-set strategies

We compare three ways of choosing the initial 200 molecules.

### 1. Target-stratified initialization

This is the existing benchmark strategy.

- Uses train-pool target values.
- Selects molecules across 12 target-value ranges.
- Does not use validation or test labels.
- Existing paper-ready runs are reused; they are not rerun or modified.

### 2. Uniform-random initialization

- Chooses 200 train-pool molecules randomly.
- Uses a fixed seed, so the selection is reproducible.
- Does not use target values.

### 3. ECFP/Tanimoto k-center initialization

This is a label-free chemical-diversity strategy.

- Represents each molecule with a 2,048-bit ECFP4 fingerprint.
- Measures molecular similarity using Tanimoto similarity.
- Starts from one reproducibly seeded molecule.
- Repeatedly adds the molecule furthest from the molecules already selected.
- Stops after selecting 200 molecules.
- Does not use target values.

In simple terms, this strategy tries to choose 200 chemically different
molecules spread across the available train pool.

## What remains unchanged?

Only the initial 200 molecules change. We preserve:

- the same dataset;
- the same train pool;
- the same validation molecules;
- the same test molecules;
- the same target transformations;
- the same model architectures;
- the same acquisition batch size of 48;
- the same maximum of 10 acquisition rounds;
- the same calibration procedure;
- the same training schedule;
- the same random seeds;
- the same MC-Dropout and Deep Ensemble definitions.

The validation and test CSV files in the new split bundles were checked to be
byte-for-byte identical to the locked originals.

The locked roots are not modified:

```text
outputs_splits_final/
out_mc_dropout_paper_ready/
out_ensemble_paper_ready/
```

## Experimental scope

The ablation covers:

```text
Endpoints:
  KSOL
  HLM CLint
  Caco-2 Permeability Efflux

Acquisition methods:
  random
  epistemic
  coreset

Uncertainty backends:
  MC-Dropout
  Deep Ensemble

Seeds:
  0 through 9

Rounds:
  0 through 10
```

The two new initialization strategies therefore require many complete active-
learning trajectories. Existing target-stratified trajectories are reused as
the third comparison group.

## Files we added

### Initial-set generator

```text
code/shared/make_initialization_ablation_splits.py
```

This creates the uniform-random and k-center initial sets, copies the unchanged
partitions, records provenance information, and validates each new bundle.

### Analysis program

```text
code/shared/initialization_ablation_analysis.py
```

After training finishes, this program will compare epistemic and Core-set
against random acquisition under each initialization strategy.

It will also test whether the active-learning effect changes between starting-
set strategies.

### SLURM job script

```text
slurm/initialization_ablation/run_chunk.sbatch
```

This runs one separately namespaced portion of the GPU experiment.

### Tests

```text
tests/test_initialization_ablation.py
```

These tests check deterministic selection, unique selected molecules, invalid
input handling, exact sign-flip inference, and multiple-testing correction.

### Job manifest

```text
runs/task9_job_manifest.tsv
```

This records each submitted job, its seed range, output root, log directory,
dependency, and job ID.

## Generated initial-set artifacts

The new split bundles are isolated under:

```text
outputs_splits_initialization_ablation/
  uniform_random/
  ecfp_kcenter/
```

We generated:

- 2 new initialization strategies;
- 3 endpoints;
- 10 seeds;
- 60 total split bundles.

Every bundle contains exactly 200 unique initial molecules. Metadata states
that selection did not use target labels and records hashes of the source
locked artifacts.

## Validation already completed

Before submitting the full jobs, we checked that:

- all 60 new bundles contain the expected files;
- every initial set contains 200 unique train-pool molecules;
- train-pool identities and labels are unchanged;
- validation and test partitions are unchanged;
- the new metadata records label-free initialization;
- Python compilation succeeds;
- all focused initialization and statistical tests pass;
- a one-seed, one-endpoint, one-round MC-Dropout smoke test succeeds;
- the equivalent Deep Ensemble smoke test succeeds;
- smoke output schemas pass validation;
- the joint backend validator passes;
- random acquisition selects the same 32 smoke-test molecules for both
  backends.

The smoke used 32 rather than 48 acquisitions because fast mode intentionally
uses a smaller batch. Full jobs use the locked batch size of 48.

## Submitted GPU jobs

The original five-seed jobs `23230–23237` were cancelled after the first job's
progress showed that it would exceed the cluster's 24-hour limit. Its partial
output was moved outside the active analysis root.

The replacement uses one seed and one endpoint per array task:

| Wave | Array job | Initialization | Backend | Tasks |
|---:|---:|---|---|---:|
| 1 | 23264 | Uniform random | MC-Dropout | 30 |
| 2 | 23265 | Uniform random | Deep Ensemble | 30 |
| 3 | 23266 | ECFP k-center | MC-Dropout | 30 |
| 4 | 23267 | ECFP k-center | Deep Ensemble | 30 |

Every task has the 24-hour cap. The `%1` array throttle allows only one task in
an array to run, and the four arrays form a strict `afterok` chain. This keeps
only one GPU task active on the account and prevents overlapping writes.

Expected run outputs are under:

```text
out_initialization_ablation/<initialization>/<backend>/seed<0-9>/<endpoint>/
```

Logs are under `logs/initialization_ablation/`; the complete cancellation and
replacement history is recorded in `runs/task9_job_manifest.tsv`.

## How will the results be analyzed?

For every endpoint, backend, seed, and initialization strategy, we calculate:

```text
Epistemic effect = epistemic metric − random metric
Core-set effect  = Core-set metric − random metric
```

For RMSE and MAE, a negative result means the active-learning method did better
than random acquisition. A positive result means random did better.

We then compare those effects between initialization strategies. For example:

```text
Effect under uniform initialization
minus
Effect under target-stratified initialization
```

The ten seeds are the experimental replicates. The analysis uses:

- 10,000 seed-bootstrap resamples for confidence intervals;
- exact paired sign-flip tests over the ten seed differences;
- Benjamini–Hochberg correction for multiple comparisons.

The 10,000 resamples improve numerical precision; they do not turn ten seeds
into 10,000 independent experiments.

## What has not been done yet?

The long GPU chain is still running. Therefore, we have not yet:

- validated every full output;
- checked random-acquisition identity across every full round;
- run the final ablation analysis;
- interpreted the results;
- changed the manuscript based on this experiment;
- marked Task 9 complete.

No scientific conclusion about initialization should be drawn until all jobs
finish and the full validation and paired analysis pass.

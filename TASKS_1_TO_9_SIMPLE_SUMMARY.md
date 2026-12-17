# Tasks 1–9: Simple Project Summary

## The project in one paragraph

This project tests active-learning methods for ADMET regression under a very
difficult evaluation setup. Molecules are split by chemical clusters, so the
test set contains held-out chemotypes that cannot be selected during active
learning. We compare MC-Dropout and Deep Ensemble uncertainty, while keeping
the data, model architecture, label budget, calibration, and acquisition rules
matched. Tasks 1–9 improve the statistics, wording, transparency, baselines,
and sensitivity checks around that benchmark.

## Current overall status

| Task | Short description | Status |
|---:|---|---|
| 1 | Correct statistical inference | Complete |
| 2 | Correct for multiple testing | Complete |
| 3 | Regenerate results and manuscript claims | Complete |
| 4 | Rename the covariance acquisition method | Complete |
| 5 | Disclose target-informed initialization | Complete |
| 6 | Narrow the scientific claim | Complete |
| 7 | Correct conformal and causal wording | Complete |
| 8 | Add a classical Random Forest baseline | Complete |
| 9 | Test alternative initial labeled sets | Incomplete run; recovery pending |

---

# Task 1 — Correct statistical inference

## The problem

The old analysis mostly resampled test molecules. This measured uncertainty
among molecules but did not fully represent variation across the ten data
splits and training runs.

The real experimental replicates are the ten matched seeds.

## What we changed

For each seed, we first calculate the paired difference between two methods on
the same test molecules. We then analyze those ten seed-level differences.

The revised analysis uses:

- the mean paired seed difference as the main effect;
- 10,000 bootstrap resamples of the ten seeds for confidence intervals;
- an exact paired sign-flip test;
- an exact sign test as a sensitivity check;
- machine-readable storage of every seed-level difference.

MBPB is handled explicitly: seeds 0, 5, and 6 end at round 9 because round 10
is unavailable, while the other seeds end at round 10.

## Why this matters

The new intervals are more honest about run-to-run and split-to-split
variability. Some results that looked significant under molecule-only
resampling no longer looked significant when the ten seeds were treated as the
replicates.

## Important clarification

The 10,000 bootstrap resamples improve numerical precision. They do not create
10,000 independent experiments; there are still ten experimental replicates.

---

# Task 2 — Correct for multiple testing

## The problem

The project compares many endpoints, methods, metrics, and backends. If every
raw p-value is interpreted separately, some findings may appear significant by
chance.

## What we changed

We added Benjamini–Hochberg false-discovery-rate correction.

Every aggregate statistical result now stores:

- the hypothesis-family name;
- the number of tests in that family;
- the raw p-value;
- the adjusted q-value;
- the raw significance decision;
- the adjusted significance decision.

The main within-backend RMSE families contain 48 tests per backend. We also
performed a stricter sensitivity correction over all 96 within-backend RMSE
tests together.

## Main result

For acquisition method versus random acquisition:

```text
MC-Dropout:    5/48 raw RMSE findings, 0/48 after BH correction
Deep Ensemble: 2/48 raw RMSE findings, 0/48 after BH correction
Pooled family: 0/96 after BH correction
```

This means no active-learning-versus-random RMSE result survived the planned
multiple-testing correction.

---

# Task 3 — Regenerate the results and rewrite the manuscript

## What we did

We archived the old inferential outputs and regenerated the canonical analysis
using the corrected seed-level statistics and multiplicity correction.

We updated:

- `paper.tex`;
- `supplementary.tex`;
- `toc.tex`;
- generated supplementary tables;
- generated supplementary figures;
- machine-readable analysis CSVs;
- the Overleaf upload ZIP.

We also added supplementary plots showing paired seed-level differences.

## How the claims changed

The manuscript now separates:

- descriptive improvements and worsenings;
- raw p-value findings;
- multiplicity-adjusted discoveries.

Claims based on the old molecule-only intervals were removed or rewritten.
Core-set and backend-superiority statements were made more cautious.

## Validation

Both the main paper and supplement were compiled and visually inspected. The
real UMAP and cluster figures were restored, and the Overleaf ZIP passed an
integrity check.

---

# Task 4 — Rename the covariance acquisition method

## The problem

The method stored as `batchbald` was inspired by BatchBALD, but it was not the
original BatchBALD joint-mutual-information algorithm.

## What we changed

The manuscript-facing name is now:

> **Noise-Normalized Covariance Acquisition (NN-Cov)**

The paper states that NN-Cov is inspired by BatchBALD's information-gain idea
but is not the original BatchBALD algorithm.

## Reproducibility decision

Existing code, directories, and machine-readable artifacts still use the key:

```text
batchbald
```

We did not rename or rewrite old result files. Only human-facing display labels
were changed.

---

# Task 5 — Disclose target-informed initialization

## The issue

The original initial set of 200 molecules is not selected without labels. It
uses train-pool target values and divides them into 12 regression bins to form
a target-balanced starting set.

## What we added to the manuscript

The paper now clearly states that:

- train-pool target labels are used to choose the initial 200 molecules;
- validation and test labels are not used;
- this reduces target-range imbalance;
- it is not directly possible in a real prospective unlabeled campaign;
- it may create an unusually informative starting set;
- it may partly explain why random acquisition is competitive.

Task 9 was created to test this issue experimentally.

---

# Task 6 — Narrow the scientific claim

## The problem

The results should not be presented as a universal conclusion about all ADMET
active learning.

## The corrected scope

The benchmark is now described as a controlled stress test under:

> **strict chemotype-cluster extrapolation**

Whole test chemotypes are absent from the acquisition pool. No acquisition
method can request labels for molecules from those held-out test clusters.

## Current headline conclusion

Under this strict extrapolation setting, uncertainty-guided acquisition does
not consistently outperform matched random acquisition.

This is presented as a useful boundary condition: it identifies a difficult
setting where extra acquisition complexity is not consistently justified. It
is not presented as proof that active learning never works for ADMET.

---

# Task 7 — Correct conformal and causal language

## Conformal-interval wording

The manuscript previously risked implying stronger guarantees than the setup
supports.

It now calls the intervals:

> **empirically calibrated intervals**

Calibration uses validation data only. However, validation and test contain
different held-out chemical clusters, so ordinary exchangeability assumptions
may not hold. The paper therefore reports observed test coverage without
claiming an unconditional finite-sample coverage guarantee under chemotype
shift.

## Causal wording

Post-hoc actionability analyses show associations, not proven causes. We
removed causal phrases such as “we trace this shortfall to” and replaced them
with cautious wording such as “our post-hoc analyses associate this pattern
with.”

The practical conclusion was also softened: reliable labels are described as
a major constraint in addition to model expressiveness, not the only binding
constraint.

## Final consistency audit

After Tasks 1–7, we audited the complete manuscript for:

- stale statistical claims;
- overgeneralized conclusions;
- causal overstatement;
- incorrect conformal guarantees;
- inconsistent method names;
- TeX and layout problems.

The main paper and supplement compiled and passed visual inspection.

---

# Task 8 — Add a classical ADMET baseline

## Why we did this

The main predictor is a graph neural network. Task 8 asks whether a traditional
molecular machine-learning model is competitive when trained on exactly the
same final random-acquisition labeled data.

## Model used

We implemented a Random Forest using:

- 2,048-bit chiral ECFP4 fingerprints;
- nine RDKit molecular descriptors;
- 500 trees;
- square-root feature sampling;
- a minimum leaf size of one;
- fixed, prespecified hyperparameters.

No validation- or test-driven tuning was performed. Median imputation was fit
only on labeled training data. Test data were used only for final evaluation.

## Matching

The Random Forest uses the exact labeled set from the final random-acquisition
trajectory for every endpoint and seed.

It verifies:

- labeled-set size;
- train-pool index mapping;
- test-molecule alignment;
- test-label agreement.

There are 80 fits: eight paper endpoints times ten seeds. MBPB uses round 9 for
the three seeds where round 10 is unavailable.

## Results in simple terms

The result depends on the endpoint and metric.

After correction:

- RMSE favored the Random Forest in 5 endpoint/backend comparisons;
- RMSE favored a GNN in 6 comparisons;
- MAE favored the Random Forest in 1 comparison;
- MAE favored a GNN in 13 comparisons.

The Random Forest was competitive for some endpoint/metric combinations, but
the result does not support a universal claim that either Random Forests or
GNNs are always better. These results are now incorporated into the manuscript
and supplement.

## Important interpretation

This is a predictor-competitiveness check. It is not a comparison of Random
Forest uncertainty against MC-Dropout or Deep Ensemble uncertainty.

## Files

```text
code/classical_baseline/run_fixed_data_rf.py
code/classical_baseline/requirements.txt
tests/test_fixed_data_rf.py
out_classical_rf_fixed_data/       # generated, ignored output
```

---

# Task 9 — Test alternative initial labeled sets

## Status

Task 9 is still running. Preparation, split generation, smoke tests, and SLURM
submission are complete, but final results are not yet available.

## Scientific question

Does active-learning performance change when the initial 200 molecules are
selected without using target values?

## Three initialization strategies

### Target-stratified

- Existing benchmark strategy.
- Uses train-pool target labels and 12 target bins.
- Existing paper-ready runs are reused.

### Uniform random

- Selects 200 train-pool molecules randomly and reproducibly.
- Does not use target labels.

### ECFP/Tanimoto k-center

- Uses molecular fingerprints and Tanimoto distance.
- Repeatedly selects a molecule far from those already selected.
- Tries to create a chemically diverse starting set.
- Does not use target labels.

## Scope

```text
Endpoints: KSOL, HLM CLint, Caco-2 Permeability Efflux
Methods: random, epistemic, coreset
Backends: MC-Dropout, Deep Ensemble
Seeds: 0–9
Rounds: 0–10
```

## What remains fixed

Only the initial 200 molecules change. Train, validation, and test partitions,
target transformations, architecture, calibration, label budget, acquisition
rules, and training schedule remain fixed.

We generated 60 new split bundles. Every validation and test CSV was verified
to be byte-for-byte identical to the locked source artifact.

## Validation completed before the long run

- Initial sets contain 200 unique train-pool molecules.
- Selection metadata confirms no target labels were used.
- Python and statistical tests pass.
- MC-Dropout smoke test passes.
- Deep Ensemble smoke test passes.
- Output schemas pass.
- Joint-backend validation passes.
- Random acquisition selected identical molecules across backends in the smoke.

## Submitted jobs

The original jobs `23230–23237` were cancelled because their five-seed chunks
would exceed the 24-hour limit. The work was safely rechunked into four arrays:

```text
23264–23267
```

Each of the 30 tasks per array runs only one seed and one endpoint. The `%1`
throttle and strict dependency chain keep only one task running at a time. The
cancelled partial output is isolated and will not be analyzed.

## Planned analysis

For each initialization strategy, we will calculate:

```text
Epistemic metric − Random metric
Core-set metric  − Random metric
```

For RMSE and MAE, negative values favor the active-learning method and positive
values favor random acquisition.

We will then compare these active-learning effects between initialization
strategies using:

- ten paired seed differences;
- 10,000 seed-bootstrap resamples;
- exact paired sign-flip tests;
- Benjamini–Hochberg correction.

No Task 9 scientific conclusion will be made until all full jobs, validators,
and paired analyses complete.

A more detailed Task 9 explanation is available in:

```text
TASK9_INITIALIZATION_ABLATION.md
```

---

# Important protected outputs

The validated benchmark remains unchanged:

```text
outputs_splits_final/
out_mc_dropout_paper_ready/
out_ensemble_paper_ready/
analysis/final_paper_ready/
```

New sensitivity studies and baselines use separate roots. We do not silently
rewrite locked scientific outputs.

# Main conclusions so far

1. Seed-level inference is less optimistic and more appropriate than the old
   molecule-only uncertainty calculation.
2. No within-backend active-learning-versus-random RMSE finding survives the
   planned multiple-testing correction.
3. The conclusion is limited to strict chemotype-cluster extrapolation.
4. Empirical interval calibration under this shift is not an unconditional
   conformal guarantee.
5. The target-informed initial set is useful retrospectively but unrealistic
   for a genuinely unlabeled prospective campaign.
6. A classical Random Forest is competitive in some cases, but neither it nor
   the GNN is universally superior.
7. Task 9 will show whether the choice of initial labeled set changes the
   active-learning-versus-random result.

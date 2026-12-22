# ADMET revision follow-ups

## How to use this queue

When asked to **fix the next one**, resume the current item if it is in progress
or waiting on a run. Otherwise, take the first open item in rank order. Work on
one item per request. Keep it open until its completion criteria are met and
verified. If a run is pending, record the job IDs and what still needs checking
before ending the session. Follow the run authorization and artifact guidance
in [AGENTS.md](../AGENTS.md).

For each completed item, record the result, relevant files or run IDs, and the
checks performed in the outcome log. Update the manuscript, Supporting
Information, and confidential response where the result changes them. A
validated null or inconclusive result can close an experiment if the comparison
addresses the question and the answer states its limits.

## Ranked queue

Priority and difficulty are each scored from 1 to 5. Priority 5 covers a
central validity or interpretation issue, 4 covers a direct follow-up, and 3
covers a narrower limitation. Difficulty 1 is a small edit or figure, 2 is
manual verification or analysis of existing outputs, 3 is a targeted rerun, 4
is an experimental extension, and 5 is a broad rerun or external validation.
The combined score is **twice the priority minus the difficulty**. Higher
scores come first. Ties favor higher priority, then dependencies and scope.
Difficulty describes the work involved and excludes queue time.

| Rank | Follow-up | Priority | Difficulty | Score | Status |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | Verify every literature claim against its source | 5 | 2 | 8 | Done |
| 2 | Stabilize the Efflux inverse-transform comparison | 5 | 3 | 7 | Done |
| 3 | Add distributions for the three identity-transformed targets | 4 | 1 | 7 | Done |
| 4 | Quantify intrinsic diversity, density, and activity variation by endpoint | 4 | 2 | 6 | Done |
| 5 | Rerun the benchmark with a prospective label protocol | 5 | 5 | 5 | Ongoing |
| 6 | Replicate the acquisition comparison on an independent dataset | 5 | 5 | 5 | [Ready for Jana](independent_replication.md) |
| 7 | Validate diagnostics for choosing an acquisition policy in advance | 5 | 5 | 5 | Open |
| 8 | Test multi-stage acquisition schedules | 4 | 4 | 4 | Open |
| 9 | Test a finer similarity gradient within analog series | 4 | 4 | 4 | Open |
| 10 | Compare MBPB at a common label budget across all seeds | 3 | 2 | 4 | Open |
| 11 | Repair and validate RF prediction intervals | 3 | 3 | 3 | Open |
| 12 | Isolate the role of the variance head in acquisition | 3 | 4 | 2 | Open |
| 13 | Compare GNN warm starts with retraining from scratch | 3 | 4 | 2 | Open |

## Completion criteria

1. **Literature audit.** Check every substantive claim supported by a citation
   against the cited paper or primary source. Record the passage, table, or
   figure that supports the claim and correct any mismatches. Rebuild the
   affected documents. Bibliographic metadata checks alone are insufficient.
2. **Efflux inverse transform.** Reproduce the capped prediction and quantify
   its effect on the comparison. Select a numerically stable protocol using
   training and validation data. Rerun the affected matched Efflux comparisons
   and report their sensitivity alongside the original results.
3. **Target distributions.** Add training-pool raw distributions for LogD,
   KSOL, and Caco-2 Papp A→B using the same seed as the existing transformed
   panels. Label these as identity transforms. Verify the figure covers all
   eight endpoints and the supplement compiles.
4. **Endpoint characteristics.** Measure chemical diversity and local density
   directly from the molecular representations. Add a justified measure of
   local response or structure–activity variation. Relate these summaries to
   matched acquisition effects and label the associations descriptive.
5. **Prospective label protocol.** Prespecify an initial set selected without
   pool labels and a transform-family rule that excludes held-out outcomes.
   Fit transforms using available labels only. Rerun the primary comparisons
   across all eight endpoints in separate output roots and compare them with
   the locked benchmark. Use item 2's verified Efflux treatment where relevant.
6. **Independent dataset.** Document dataset provenance, endpoint mapping,
   overlap with ExpansionRx, and split design. Use matched random controls and
   the prospective label protocol from item 5. Report which findings transfer
   and where acquisition effects differ.
7. **Pre-acquisition diagnostics.** Define candidate predictors using only
   labeled validation data and unlabeled pool structure, informed by item 4.
   Prespecify a policy-selection rule and evaluate it on held-out endpoints or
   the independent dataset from item 6. Compare with random and fixed-policy
   baselines and report whether the diagnostics add predictive value.
8. **Multi-stage policies.** Prespecify a set of schedules that switch between
   exploration and exploitation, including a three- or four-stage design.
   Compare schedules with matched random and fixed-policy baselines at
   identical budgets. Document switch rules and test seed-level effects.
9. **Analog-series similarity.** Add controlled analog-overlap settings between
   the existing split regimes and measure the achieved similarity. Match
   seeds, labeling budgets, and baselines. Report whether the effect of
   diversity-aware selection changes with overlap. Check the Efflux treatment
   from item 2 if that endpoint is included.
10. **MBPB budget.** Verify eligibility at a common full-label budget using
    the locked artifacts. Recompute the paired results at that budget across
    all seeds and report how they compare with the variable-final-round
    analysis. A separate smaller-batch run is needed to assess ten full rounds.
11. **RF intervals.** Reproduce the MBPB interval collapse and HLM CLint
    undercoverage. Select a numerically stable calibration procedure using
    training and validation data. Check held-out coverage and width, and verify
    the matched point-prediction results separately.
12. **Variance head.** Compare heteroscedastic and input-independent noise
    under a common likelihood while keeping the fused representation fixed.
    Test both an epistemic rule and an explicitly noise-aware rule against
    matched random acquisition. Report whether input-dependent variance
    changes the acquisition result, with any remaining limitations.
13. **GNN refitting.** Compare warm starts and from-scratch refits of the same
    GNN with matched splits, seeds, and labeling budgets. Report paired
    acquisition effects and computational cost. Document the training and
    early-stopping budgets for each arm.

## Outcome log

Record each item's status, evidence, and remaining work here as it progresses.

### 1. Literature audit — complete, 21 December 2026

The [citation ledger](literature_audit.md) records primary-source evidence for
56 bibliography entries and 83 source mentions. The revision corrects the
scope of prior benchmarks, the description of Bailey's batch optimizer, the
ensemble-size attribution, and the claims about out-of-distribution acquisition
and calibration. The manuscript, Supporting Information, and confidential
point-by-point response were rebuilt with Tectonic. Every active citation
matches a ledger entry, every bibliography entry appears in first-citation
order, and all document references resolve. The refreshed Overleaf bundle
contains 21 verified source files. The next open item is the Efflux
inverse-transform comparison.

### 2. Efflux inverse transform — complete, 21 December 2026

The capped MC-Dropout prediction exceeded the fitted Box–Cox inverse's
upper domain boundary. The [CPU replay](experiments.md#efflux-inverse-transform-sensitivity)
continues the inverse along its tangent beyond the maximum initial or
validation label. This evaluates the same fitted predictions and acquisition
trajectories across both backends, three splits, and ten seeds. The joint
validator passed all 30 matched split–seed pairs. The replay verified 1,980
archived evaluations before recomputing the original inference families.

Round-6 RMSE in the affected run fell from 48,112.24 to 14.25. The random-split
MC-Dropout mean acquisition effects fell from about −483 to −0.198 for
Epistemic Top-k and −0.232 for Core-set. The three original adjusted
within-split findings persisted, and no adjusted split interaction was
detected (minimum q = 0.793). The
[analysis snapshot](../analysis/efflux_inverse_sensitivity/) records the
original and replayed results. The scope is Efflux point evaluation in the
similarity study. The manuscript, Supporting Information, and confidential
response were rebuilt. Next is item 3, the identity-transformed target
distributions.

### 3. Target distributions — complete, 21 December 2026

[Figure S7](../supplementary/figures/target_transform_distributions.pdf)
now covers all eight endpoints using the locked strict-cluster seed-0
training pools. The identity panels show LogD (3,406 molecules), KSOL
(3,307), and Caco-2 Papp A→B (1,416) in original units. The other five
endpoints have both raw and standardized transformed views. All fitted
powers match the existing seed-0 column of the parameter table.

Run `python3 code/shared/plot_target_distributions.py` to regenerate the
vector figure. The plotting code checks that each histogram includes every
training-pool observation. Figure S7 was inspected on page 14 of the
compiled Supporting Information. The manuscript, Supporting Information,
and confidential response were rebuilt and the Overleaf bundle verified.
Next is item 4, quantifying intrinsic endpoint diversity, density, and
activity variation.

### 4. Endpoint characteristics — complete, 21 December 2026

The [analysis snapshot](../analysis/endpoint_characteristics/) combines
size-matched ECFP4 diagnostics from 80 locked training pools with 960
paired final-RMSE effects. With 600 molecules per sample, fifth-neighbor
similarity ranged from 0.533 to 0.631 and local activity rank differences
ranged from 0.581 to 0.733 of arbitrary-pair differences. Local variation
had the largest descriptive rank correlation with the pooled BADGE-style
and Core-set effects (Spearman ρ = 0.48, leave-one-endpoint-out range
0.21–0.68). Global diversity and local density each had an absolute
correlation of 0.05 with those effects. The associations describe eight
endpoints from one chemistry collection.

The [experiment guide](experiments.md#training-pool-characteristics)
records the calculation. Two regression tests passed in the project
container, and the paired summaries and rank correlations were checked
against the archived tables. Supporting Information Table S14 reports
the metrics alongside the matched effects. The manuscript, supplement,
and confidential response were rebuilt and the Overleaf bundle verified.
Next is item 5, the prospective-label-protocol rerun.

### 5. Prospective labeling protocol — ongoing, submitted 22 December 2026

[The prospective protocol](experiments.md#prospective-labeling-protocol)
fixes the original partitions and uses 200 uniformly selected starting
molecules. Transform choices and power fits use initial labels. Efflux
uses the verified point inverse with its tangent knot set from initial and
validation labels. The split generator verified all 80 partitions and
both backends passed a round-one smoke test with matching ordered random
acquisitions. All 80 prospective transform fits and the 20 locked Efflux
inverse inputs were also checked independently.

First array **4757** contains task 0 (MC Dropout, seed 0) and task 10
(Deep Ensemble, seed 0). It was pending for resources when submitted.
The current account permits one GPU job at a time. Each task requests
20 hours and covers the eight endpoints for one backend and seed. The
local `admet-prospective` tmux session feeds the remaining tasks as slots
open, records job IDs in `runs/prospective_job_history.jsonl`, and queues
CPU comparison once the 160 cells have validated.

Completion still requires the SLURM results, validation of the paired
analysis, and integration into the manuscript, Supporting Information, and
confidential response. The launch code is in commit `5117d81`.

### 6. Independent replication — ready for Jana

The [replication handoff](independent_replication.md) gives Jana the dataset
requirements, a split-preparation command, and a GPU launcher for her own
checkout and HPC account. The prospective protocol is available for the
independent pilot while item 5 is ongoing. The final cross-dataset
comparison uses item 5's observed results once they are available.

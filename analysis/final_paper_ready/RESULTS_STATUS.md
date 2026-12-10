# Final Paper-Ready Results Status

Date: 2026-06-19

## Scope

The paper-ready roots integrate fixed Caco-2 Permeability Efflux artifacts into the main paper analysis without rerunning training.

Included endpoints:

```text
LogD
KSOL
HLM CLint
MLM CLint
Caco-2 Papp A->B
Caco-2 Permeability Efflux
MPPB
MBPB
```

Excluded endpoint:

```text
MGMB
```

## Copy Policy

New composite roots were created and the original final/fix roots were not mutated.

Composite roots:

```text
out_mc_dropout_paper_ready/
out_ensemble_paper_ready/
```

Sources:

```text
Non-Efflux endpoints:
  out_mc_dropout_final/
  out_ensemble_final/

Caco-2 Permeability Efflux only:
  out_mc_dropout_efflux_fix/
  out_ensemble_efflux_fix/
```

Copied subtrees:

```text
outputs/
outputs_predictions/
outputs_acquisition/
metadata/
outputs_summary/
```

## Composite Root Counts

Observed counts per backend:

| Backend | Prediction CSVs | Selected-acquisition CSVs | Initial-acquisition CSVs | Metadata JSONs |
|---|---:|---:|---:|---:|
| MC Dropout | 6139 | 5579 | 560 | 6139 |
| Deep Ensemble | 6139 | 5579 | 560 | 6139 |

The theoretical fully complete round-0..10 expectation for eight endpoints is 6160 prediction files, 5600 selected-acquisition files, and 6160 metadata files per backend. The observed roots are 21 files short because both source final roots are missing MBPB seed 0, seed 5, and seed 6 at round 10 for all seven acquisition methods. This missingness is inherited, matched across backends, and was not introduced by the Efflux integration. The paired analysis was run with `--round final`, which uses the final common available round for each matched endpoint/seed/method comparison.

Endpoint check:

```text
exactly eight paper endpoints present
MGMB files present: 0
```

## Validation

Commands run:

```bash
python3 code/shared/schema_validator.py --out_root out_mc_dropout_paper_ready
python3 code/shared/schema_validator.py --out_root out_ensemble_paper_ready

python3 code/shared/joint_validator.py \
  --root_a out_mc_dropout_paper_ready \
  --root_b out_ensemble_paper_ready \
  --name_a mc_dropout \
  --name_b deep_ensemble \
  --max_round 10
```

Results:

```text
MC Dropout schema validation: PASS
Deep Ensemble schema validation: PASS
Joint validation: PASS ("OK - no joint protocol mismatches found.")
```

Numeric sanity:

```text
summary metric nonfinite values: 0 for both backends
paired-analysis metric-column nonfinite values: 0 for all regenerated paired CSVs
Efflux prediction science-column nonfinite values: 0 for both backends
```

## Regenerated Analysis

Paired seed-level analysis (regenerated 2026-07-29 after archiving the prior molecule-only inferential outputs to `analysis/archive_pre_seed_inference_2026-08-13/`):

```bash
python3 code/shared/paired_analysis.py \
  --root_a out_mc_dropout_paper_ready \
  --root_b out_ensemble_paper_ready \
  --name_a mc_dropout \
  --name_b deep_ensemble \
  --split_mode cluster \
  --endpoints 'LogD,KSOL,HLM CLint,MLM CLint,Caco-2 Papp A->B,Caco-2 Permeability Efflux,MPPB,MBPB' \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --round final \
  --n_boot 10000 \
  --out_dir analysis/final_paper_ready/paired_analysis
```

Paired-analysis outputs:

```text
within_mc_dropout_per_seed.csv: 2880 rows
within_deep_ensemble_per_seed.csv: 2880 rows
cross_backend_per_seed.csv: 3360 rows
within_mc_dropout_mean_bootstrap.csv: 288 rows
within_deep_ensemble_mean_bootstrap.csv: 288 rows
cross_backend_mean_bootstrap.csv: 336 rows

RMSE comparisons against random: 48 per backend
cross-backend RMSE endpoint-method cells: 56
```

Actionability diagnostics:

```bash
python3 code/shared/actionability_analysis.py \
  --root_a out_mc_dropout_paper_ready \
  --root_b out_ensemble_paper_ready \
  --name_a mc_dropout \
  --name_b deep_ensemble \
  --split_root outputs_splits_final \
  --split_mode cluster \
  --endpoints 'LogD,KSOL,HLM CLint,MLM CLint,Caco-2 Papp A->B,Caco-2 Permeability Efflux,MPPB,MBPB' \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --max_round 10 \
  --paired_dir analysis/final_paper_ready/paired_analysis \
  --out_dir analysis/final_paper_ready/actionability
```

Actionability outputs:

```text
uncertainty rows: 49112
batch rows: 11158
response rows: 11158
joined rows: 11158
endpoint summary rows: 24
```

Compute diagnostics:

```bash
python3 code/shared/compute_report.py \
  --root_a out_mc_dropout_paper_ready \
  --name_a mc_dropout \
  --root_b out_ensemble_paper_ready \
  --name_b deep_ensemble \
  --split_mode cluster \
  --endpoints 'LogD,KSOL,HLM CLint,MLM CLint,Caco-2 Papp A->B,Caco-2 Permeability Efflux,MPPB,MBPB' \
  --seeds 0,1,2,3,4,5,6,7,8,9 \
  --out_dir analysis/final_paper_ready/compute
```

Compute report output:

```text
analysis/final_paper_ready/compute/compute_report.txt
analysis/final_paper_ready/compute/compute_agg_mc_dropout.csv
analysis/final_paper_ready/compute/compute_agg_deep_ensemble.csv
analysis/final_paper_ready/compute/compute_per_round_mc_dropout.csv
analysis/final_paper_ready/compute/compute_per_round_deep_ensemble.csv
```

## Key Regenerated Paper Counts

The mean of ten paired seed-level differences is the estimand. Confidence intervals use 10,000 paired-seed resamples; raw p-values use exact two-sided sign flips and q-values use prespecified Benjamini--Hochberg families.

Within-backend final RMSE versus random:

```text
MC Dropout: descriptive negative/positive effects = 14/34; raw p<0.05 = 5/48; BH q<0.05 = 0/48.
Deep Ensemble: descriptive negative/positive effects = 19/29; raw p<0.05 = 2/48; BH q<0.05 = 0/48.
Pooled 96-test sensitivity family: BH q<0.05 = 0/96.
```

Cross-backend endpoint-method cells after metric-specific BH correction:

```text
RMSE: descriptive DE-lower/MC-lower = 45/11; raw rejects = 15/56; adjusted DE/MC = 7/0.
MAE: descriptive DE-lower/MC-lower = 52/4; raw rejects = 15/56; adjusted DE/MC = 5/0.
NLL: descriptive DE-lower/MC-lower = 54/2; raw rejects = 38/56; adjusted DE/MC = 29/0.
ACE95: descriptive DE-lower/MC-lower = 28/28; raw rejects = 1/56; adjusted DE/MC = 0/0.
```

MBPB aggregate rows explicitly report rounds 9--10: three paired seeds use final common round 9 and seven use round 10.

## Efflux Sanity Notes

Caco-2 Permeability Efflux fixed rerun sanity:

| Backend | Mean PICP | Min PICP | Upper-cap fraction | Mean original-unit interval width |
|---|---:|---:|---:|---:|
| MC Dropout | 0.9727 | 0.8609 | 0.2593 | 254797.20 |
| Deep Ensemble | 0.9722 | 0.8348 | 0.2313 | 227687.63 |

Interpretation:

```text
Efflux coverage is no longer catastrophic and remains near the 0.95 target on average.
Original-unit interval widths can still be dominated by the Box-Cox inverse upper cap at 1e6.
Efflux interval-width claims should therefore be interpreted only alongside coverage.
```

## Paper Integration

`paper.tex` was updated to use `analysis/final_paper_ready` outputs:

```text
seven-endpoint paper claims replaced with eight-endpoint claims where final results are discussed
initial labeled size clarified as 200 for standard endpoints and 100 for Efflux
Efflux rows added to the final-round Delta RMSE table for both backends
within-backend and cross-backend summary counts updated from regenerated paired CSVs
actionability text, method diagnostics table, endpoint interpretation table, and figure paths updated
stale analysis/final_healthy result paths removed from paper.tex
Efflux calibration/interval-width caveat added
```

Stale-claim search:

```text
seven currently validated: no matches
42 endpoint--method: no matches
49 matched: no matches
40/49, 37/49, 48/49, 10/49, 17/49: no matches
analysis/final_healthy: no matches
```

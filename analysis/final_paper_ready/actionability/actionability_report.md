# Uncertainty Actionability Diagnostics

This is a post-hoc diagnostic analysis over existing final artifacts. Test-set
predictions are used only for paper analysis; test data was not used for
acquisition, calibration, tuning, model selection, or run filtering.

Full-pool uncertainty for unselected molecules was not saved, so selected-vs-pool
uncertainty comparisons are not possible from the current artifacts. Random
selected batches are used as the empirical coverage/diversity baseline.

## Qualitative Label Counts

- `diversity_limited`: 12
- `good_uncertainty_poor_acquisition`: 7
- `actionable_uncertainty`: 5

## Endpoint Summary

| Backend | Endpoint | Label | Median uncertainty-error rho | Median next Delta RMSE vs random | RMSE wins/losses |
|---|---|---|---:|---:|---:|
| all_backends | Caco-2 Papp A->B | `good_uncertainty_poor_acquisition` | 0.214 | 0.001 | 0/0 |
| all_backends | Caco-2 Permeability Efflux | `good_uncertainty_poor_acquisition` | 0.095 | 0.003 | 0/0 |
| all_backends | HLM CLint | `diversity_limited` | 0.031 | 0.141 | 0/0 |
| all_backends | KSOL | `actionable_uncertainty` | 0.175 | -0.120 | 0/0 |
| all_backends | LogD | `diversity_limited` | 0.036 | 0.002 | 0/0 |
| all_backends | MBPB | `diversity_limited` | 0.048 | 0.018 | 0/0 |
| all_backends | MLM CLint | `diversity_limited` | 0.007 | 0.431 | 0/0 |
| all_backends | MPPB | `diversity_limited` | 0.012 | -0.010 | 0/0 |
| deep_ensemble | Caco-2 Papp A->B | `actionable_uncertainty` | 0.186 | -0.004 | 0/0 |
| deep_ensemble | Caco-2 Permeability Efflux | `actionable_uncertainty` | 0.062 | -0.001 | 0/0 |
| deep_ensemble | HLM CLint | `good_uncertainty_poor_acquisition` | 0.123 | 0.131 | 0/0 |
| deep_ensemble | KSOL | `actionable_uncertainty` | 0.176 | -0.056 | 0/0 |
| deep_ensemble | LogD | `good_uncertainty_poor_acquisition` | 0.080 | 0.002 | 0/0 |
| deep_ensemble | MBPB | `diversity_limited` | 0.052 | 0.009 | 0/0 |
| deep_ensemble | MLM CLint | `good_uncertainty_poor_acquisition` | 0.059 | 0.730 | 0/0 |
| deep_ensemble | MPPB | `diversity_limited` | -0.002 | 0.016 | 0/0 |
| mc_dropout | Caco-2 Papp A->B | `good_uncertainty_poor_acquisition` | 0.255 | 0.003 | 0/0 |
| mc_dropout | Caco-2 Permeability Efflux | `good_uncertainty_poor_acquisition` | 0.119 | 0.008 | 0/0 |
| mc_dropout | HLM CLint | `diversity_limited` | -0.048 | 0.163 | 0/0 |
| mc_dropout | KSOL | `actionable_uncertainty` | 0.174 | -0.201 | 0/0 |
| mc_dropout | LogD | `diversity_limited` | -0.019 | 0.002 | 0/0 |
| mc_dropout | MBPB | `diversity_limited` | 0.047 | 0.027 | 0/0 |
| mc_dropout | MLM CLint | `diversity_limited` | -0.062 | -0.160 | 0/0 |
| mc_dropout | MPPB | `diversity_limited` | 0.033 | -0.036 | 0/0 |

## Aggregate Diagnostics

- Median next-round Delta RMSE vs random: `0.003311`.
- Median cluster coverage ratio minus random: `-0.125`.
- Median tail fraction minus random: `0.02083`.

Negative next-round Delta RMSE vs random means a method improved more than
random over the same backend, endpoint, seed, and round.

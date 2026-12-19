# Project instructions

Read [README.md](README.md) and [STATUS.md](STATUS.md) before changing the project.
The [experiment guide](docs/experiments.md) lists entry points and artifacts.

## Locked GNN protocol

Preserve published data, endpoint definitions, architecture, acquisition,
calibration, metrics, and schemas during maintenance. Keep each extension in
its own split and output roots. The paper benchmark uses OpenADMET ExpansionRx
and independent regression for each endpoint.

| Setting | Value |
| --- | --- |
| Split | Strict chemical cluster |
| Seeds | 0–9 |
| Initial labels | From the locked endpoint and seed split |
| Acquisition | 48 per round, up to 10 rounds |
| MC Dropout | One model, 96 acquisition passes and 128 evaluation passes |
| Deep Ensemble | Five deterministic members evaluated under `torch.no_grad()` |
| Conformal calibration | Validation only, target 0.95, at most four bins with at least 12 samples |
| Shortlist multiplier | 10 |

Paper endpoints are LogD, KSOL, HLM CLint, MLM CLint, Caco-2 Papp A->B,
Caco-2 Permeability Efflux, MPPB, and MBPB. MGMB is for split and protocol audits.
A matched comparison uses the same train pool, validation and test sets, initial
labels, and transform protocol. The random policy selects identical molecules
when candidate states match. Keep backend identifiers and acquisition keys
compatible with existing artifacts. Predictions report errors in original target
units and retain transformed-scale fields for applicable calibration and NLL.

Test labels are reserved for evaluation. The original benchmark's use of
training-pool labels for the transform and target-informed start is documented
in the manuscript. Use isolated output roots to reproduce that protocol or test
an alternative. Preserve the flags that distinguish the two.

## Validation and publishing

Run focused tests for changes to code and compile affected manuscript sources.
For benchmark claims, validate file schemas and matched acquisitions before
paired analysis. Use seed-level inference and the prespecified comparison
families. Interpret interval widths alongside empirical coverage. Compare
backends on the random trajectory when attributing differences to the predictor.

Submit long SLURM runs only on explicit user request. Use separate account and
output paths for collaboration, and record job IDs, run commands, and expected
outputs. Respect the site's array, runtime, and account limits.

Keep generated raw runs, logs, checkpoints, environments, containers, and
confidential review materials local. The repository tracks validated analysis
snapshots, exact splits, and manuscript build assets. Update STATUS.md when a
study changes state.

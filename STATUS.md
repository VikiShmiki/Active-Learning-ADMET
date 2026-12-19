# Project status

| Work | State |
| --- | --- |
| Eight-endpoint GNN benchmark and fixed-data RF baseline | In the manuscript. Paired inference, figure and citation corrections, and method disclosures are included. |
| Chemical similarity study | Complete. All 180 cells validated. No adjusted split interaction in the primary outcome. |
| Target-transform and initialization sensitivity | Complete for HLM CLint and Efflux. All 40 new cells validated. No adjusted primary contrast. |
| RF active learning | Jana's backend and analysis snapshots are merged (`1378abe`). Manuscript integration and review of the exact matched comparisons remain open. |
| Separate initialization ablation | Incomplete. The uniform MC Dropout arm finished 29 of 30 cells. The dependent arms did not run. No results from the incomplete study enter the manuscript. |
| Repo cleanup | Consolidated experiment instructions, pruned redundant assets and historical launchers, and made the RF grid launcher shared across local and SLURM runs. |

Before submission, review the RF results and integrate the supported
comparisons, proofread the manuscript and supplement, and update the
confidential response and cover letter. The architecture and single-head
ablations, train/validation/test learning curves, independent dataset, and
explore-then-exploit schedules remain open reviewer requests. The original
benchmark still carries its disclosed initial-set and transform-fit limitations.

The [experiment guide](docs/experiments.md) records commands, results, and
relevant job IDs. Older task logs and the one-off launchers are available in
Git at the pre-cleanup merge `1378abe`.

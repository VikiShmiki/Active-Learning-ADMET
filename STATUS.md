# Project status

| Work | State |
| --- | --- |
| Eight-endpoint GNN benchmark and fixed-data RF baseline | In the manuscript. Paired inference, figure and citation corrections, and method disclosures are included. |
| Chemical similarity study | Complete. All 180 cells validated. No adjusted split interaction in the primary outcome. |
| Target-transform and initialization sensitivity | Complete for HLM CLint and Efflux. All 40 new cells validated. No adjusted primary contrast. |
| RF active learning | Integrated in the manuscript and supplement. Verified 1,594 ordered random-acquisition matches with the two GNN backends and audited the MBPB interval failure. |
| Focused GNN architecture ablation | SLURM array 4678 submitted. Five variants, two endpoints, five seeds. All variants passed a two-policy CPU smoke test. Results pending. |
| Separate initialization ablation | Incomplete. The uniform MC Dropout arm finished 29 of 30 cells. The dependent arms did not run. No results from the incomplete study enter the manuscript. |
| Repo cleanup | Consolidated experiment instructions, pruned redundant assets and historical launchers, and made the RF grid launcher shared across local and SLURM runs. |

The pre-ablation manuscript, Supporting Information, TOC graphic, and
local reviewer response and cover letter are prepared for author review.
The next pass will validate and integrate array 4678, update the responses
on feature fusion, the prediction head, and train/validation/test curves,
then regenerate the final files. An independent dataset and
explore-then-exploit schedules remain outside the current comparisons.
The original benchmark still carries its disclosed initial-set and
transform-fit limitations.

The [experiment guide](docs/experiments.md) records commands, results, and
relevant job IDs. Older task logs and the one-off launchers are available in
Git at the pre-cleanup merge `1378abe`.

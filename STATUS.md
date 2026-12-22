# Project status

| Work | State |
| --- | --- |
| Eight-endpoint GNN benchmark and fixed-data RF baseline | In the manuscript. Paired inference, figure and citation corrections, and method disclosures are included. |
| Chemical similarity study | Complete. All 180 cells validated. No adjusted split interaction in the primary outcome. |
| Efflux inverse sensitivity | Complete. Replayed 1,980 matched point evaluations. The affected round RMSE fell from 48,112.24 to 14.25. The same three within-split findings survived adjustment, with zero adjusted split interactions. |
| Target-transform and initialization sensitivity | Complete for HLM CLint and Efflux. All 40 new cells validated. No adjusted primary contrast. |
| Target-distribution figure | Complete. Supporting Information Figure S7 shows all eight seed-0 training-pool distributions, including the three identity transforms. |
| Endpoint characteristics | Complete. Supporting Information Table S14 relates size-matched training-pool diversity, density, and local activity variation to archived paired acquisition effects. |
| Prospective labeling protocol | Ongoing. First SLURM array 4757 submitted. The feeder queues the 20 seed/backend tasks in bounded waves, then runs the paired CPU analysis. |
| Independent replication | [Ready for Jana](docs/independent_replication.md). Dataset preparation and pilot runs can start alongside the prospective ExpansionRx jobs. |
| RF active learning | Integrated in the manuscript and supplement. Verified 1,594 ordered random-acquisition matches with the two GNN backends and audited the MBPB interval failure. |
| Focused GNN architecture ablation | Complete and integrated. SLURM arrays 4678 and 4717 produced all 100 trajectories. CPU job 4725 validated 1,100 round records and summarized 50 paired effects. The manuscript and supplement report the endpoint, feature representation, and head comparisons. |
| Separate initialization ablation | Incomplete. The uniform MC Dropout arm finished 29 of 30 cells. The dependent arms did not run. No results from the incomplete study enter the manuscript. |
| Literature audit | Complete. [Source evidence](docs/literature_audit.md) covers every manuscript citation. The manuscript, Supporting Information, and private response were rebuilt for author review. |
| Repo cleanup | Consolidated experiment instructions, pruned redundant assets and historical launchers, and made the RF grid launcher shared across local and SLURM runs. |

The manuscript, Supporting Information, TOC graphic, and confidential
reviewer response and cover letter are prepared for author review.
The [ranked follow-up backlog](docs/reviewer_followups.md) is the queue for
“fix the next one” and records what remains to be done.

The [experiment guide](docs/experiments.md) records commands, results, and
relevant job IDs. Older task logs and the one-off launchers are available in
Git at the pre-cleanup merge `1378abe`.

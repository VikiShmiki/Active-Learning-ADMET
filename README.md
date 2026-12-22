# ADMET Active Learning

This project compares acquisition policies on eight OpenADMET ExpansionRx
regression endpoints. The manuscript evaluates MC Dropout and Deep Ensemble
on matched strict chemical cluster splits. The Random Forest (RF) acquisition
backend and its analysis joined the repository in commit `1378abe`.

| Where | What to look for |
| --- | --- |
| [Code](code/) | `mc_dropout/`, `ensemble/`, `classical_baseline/`, and shared split and analysis utilities |
| [Experiments](docs/experiments.md) | Reproduction commands, run inputs, and analysis results |
| [Independent replication handoff](docs/independent_replication.md) | Item 6 dataset preparation and GPU pilot for Jana |
| [Status](STATUS.md) | What is finished and what remains before manuscript submission |
| [Analysis](analysis/) | Published numeric snapshots for the GNN, RF, and sensitivity studies |
| [Locked splits](outputs_splits_final/) and [similarity splits](outputs_splits_similarity/) | Exact train, validation, test, and initial labeled sets |
| [Manuscript](paper.tex) and [supplement](supplementary.tex) | LaTeX entry points and their checked-in assets |

## RF quick start

Use a Python environment with [the RF requirements](code/classical_baseline/requirements.txt)
or the project container. From the repository root, run a small CPU check:

```bash
python code/classical_baseline/run_rf_active_learning.py \
  --split_root outputs_splits_final --out_root out_rf_smoke \
  --endpoints KSOL --seeds 0 --methods random,epistemic \
  --mode fast --max_rounds 1 --n_jobs 1
```

The [RF grid launcher](code/classical_baseline/run_rf_local.sh) runs both
transform protocols with the locked splits. Set `RF_PYTHON`, `RF_RUN_ROOT`,
and `SPLIT_ROOT` for a separate environment or shared storage. Use
`ARMS=A` for the original protocol or `ARMS=B` for initial-label-only
fitting. The [SLURM entry point](code/classical_baseline/run_rf_slurm.sbatch)
uses the same launcher. See the [experiment guide](docs/experiments.md)
for output paths and analysis commands.

## Build and test

Compile `paper.tex` and `supplementary.tex` independently from the repository
root. The current figures and TeX inputs are included. The
[container recipe](containers/active-learning.def) supplies the GNN runtime.
The container image, raw runs, cluster logs, and confidential referee
response are stored on HPC.

```bash
tectonic paper.tex
tectonic supplementary.tex
python -m unittest discover -s tests
```

See [AGENTS.md](AGENTS.md) for the locked protocol. The acquisition identifier
`batchbald` is kept for artifact compatibility. The manuscript names this
implementation Noise-Normalized Covariance Acquisition (NN-Cov).

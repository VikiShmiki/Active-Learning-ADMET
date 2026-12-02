# ADMET Bayesian Active Learning

This repository contains code and manuscript text for protocol-matched Bayesian active learning experiments on OpenADMET ExpansionRx regression endpoints. The paper-level benchmark is a controlled stress test under strict chemotype-cluster extrapolation: held-out test chemotypes are absent from the acquisition pool, so its findings should not be generalized to all ADMET active-learning regimes. Its contribution is to identify a boundary condition under which sophisticated acquisition does not justify its added complexity over a matched random baseline.

The scientific comparison is between:

- `mc_dropout`: one stochastic-dropout model per method, seed, endpoint, and round.
- `deep_ensemble`: independently initialized deterministic ensemble members evaluated with `eval()` and `torch.no_grad()`.

The locked protocol, active task status, and non-negotiable invariants live in `AGENTS.md` and `STATUS.md`. Read both before changing code.

## Acquisition Method Naming

The manuscript-facing name **Noise-Normalized Covariance Acquisition (NN-Cov)** refers to the noise-normalized covariance method inspired by BatchBALD's information-gain motivation. It is not the original joint-mutual-information BatchBALD algorithm. For reproducibility, code, CLIs, output directories, and released machine-readable artifacts retain the legacy key `batchbald`; existing artifacts are not renamed.

## Repository Layout

```text
code/
  shared/        Backend-neutral protocol, split, validation, analysis, and report helpers.
  mc_dropout/    Unified MC-Dropout backend and CLI entrypoint.
  ensemble/      Deep Ensemble backend and CLI entrypoint.
  run_final_commands.sh
                 Sourceable SLURM helper functions for final runs.

containers/      Singularity definition files
paper.tex        Main manuscript draft
supplementary.tex
                 Standalone supplementary manuscript
```

Generated outputs, logs, split artifacts, container images, and model checkpoints are intentionally ignored by git. They remain local unless explicitly archived elsewhere.

`code/run_final_commands.sh` is a helper library, not a standalone launcher. Source it from a shell and call the function you need, for example `submit_final_chunk 0` or `validate_final_roots`. It has no hard-coded email recipient; set `MAIL_USER` only when SLURM notifications are desired.

## Lightweight Checks

```bash
python3 -m py_compile code/shared/*.py
python3 -m py_compile code/ensemble/*.py
python3 -m py_compile code/mc_dropout/*.py

python3 - <<'PY'
import sys
sys.path.insert(0, "code")
import shared
print("shared import OK")
PY
```

Full experiment runs require the Singularity image and shared split artifacts described in `STATUS.md`.

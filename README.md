# ADMET Bayesian Active Learning

This repository contains code and manuscript text for protocol-matched Bayesian active learning experiments on OpenADMET ExpansionRx regression endpoints.

The scientific comparison is between:

- `mc_dropout`: one stochastic-dropout model per method, seed, endpoint, and round.
- `deep_ensemble`: independently initialized deterministic ensemble members evaluated with `eval()` and `torch.no_grad()`.

The locked protocol, active task status, and non-negotiable invariants live in `AGENTS.md` and `STATUS.md`. Read both before changing code.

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

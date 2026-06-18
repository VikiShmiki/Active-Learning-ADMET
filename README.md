# ADMET Bayesian Active Learning

This repository contains code and manuscript text for protocol-matched Bayesian active learning experiments on OpenADMET ExpansionRx regression endpoints.

The scientific comparison is between:

- `mc_dropout`: one stochastic-dropout model per method, seed, endpoint, and round.
- `deep_ensemble`: independently initialized deterministic ensemble members evaluated with `eval()` and `torch.no_grad()`.

The locked protocol, active task status, and non-negotiable invariants live in `AGENTS.md` and `STATUS.md`. Read both before changing code.

## Repository Layout

```text
code/
  shared/        Backend-neutral protocol, split, validation, analysis, and report helpers
  mc_dropout/    Unified MC-Dropout active-learning entrypoint and prediction utilities
  ensemble/      Deep Ensemble active-learning entrypoint and ensemble utilities
  run_final_commands.sh

containers/      Singularity definition files
slurm/           Small submitted-job templates and repair run scripts
paper.tex        Manuscript draft
```

Generated outputs, logs, split artifacts, container images, and model checkpoints are intentionally ignored by git. They remain local unless explicitly archived elsewhere.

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

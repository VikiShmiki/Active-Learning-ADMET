# ADMET Bayesian Active Learning

This repository contains code, validated analysis outputs, and manuscript text for protocol-matched Bayesian active learning experiments on OpenADMET ExpansionRx regression endpoints. The paper-level eight-endpoint benchmark evaluates a strict chemotype-cluster split: held-out test chemotypes are absent from the acquisition pool, so its findings should not be generalized to all ADMET active-learning regimes. A separate three-endpoint study compares random, Bemis--Murcko scaffold, and strict-cluster partitions.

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

The validated result snapshots are versioned for collaborators:

```text
analysis/final_paper_ready/   Original eight-endpoint tables, figures, paired inference, and diagnostics
analysis/similarity_study/   Three-split learning curves, overlap diagnostics, and paired inference
analysis/transform_fit_sensitivity/   Two-endpoint transform and initialization sensitivity results
outputs_splits_final/        Locked benchmark train/validation/test and initial-set artifacts
outputs_splits_similarity/   Random, scaffold, and cluster split artifacts for the sensitivity study
supplementary/               Figure and table assets used by supplementary.tex
```

The root-level manuscript figures (`clusters.png`, `uncertainty_quality_vs_acquisition_gain.png`, and `batch_diversity_vs_next_gain.png`) are also versioned. The full per-round prediction trees (`out_*`), SLURM logs, container image, model checkpoints, and upload ZIP files remain on the HPC filesystem; they are too large or redundant for this repository. The confidential internal review-response draft is not published in this public repository.

For the completed similarity study, all 180 model cells passed validation. None of the 36 prespecified primary split-interaction tests survived BH adjustment (minimum q = 0.650). Three within-split AL-versus-random tests did, but they do not establish a change in acquisition benefit across random, scaffold, and cluster partitions. A single capped inverse-Box--Cox Efflux prediction dominates one MC-Dropout random-split mean; see `TASK10_SIMILARITY_GRADIENT.md` and the supplement before interpreting that effect.

`code/run_final_commands.sh` is a helper library, not a standalone launcher. Source it from a shell and call the function you need, for example `submit_final_chunk 0` or `validate_final_roots`. It has no hard-coded email recipient; set `MAIL_USER` only when SLURM notifications are desired.

The targeted transform-fit study compares three protocols for HLM CLint and Efflux on matched cluster splits. All 40 new runs passed validation. None of the 16 primary paired changes in the acquisition effect survived BH adjustment (minimum q = 0.453). See [the study plan and results](TARGETED_TRANSFORM_SENSITIVITY.md).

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

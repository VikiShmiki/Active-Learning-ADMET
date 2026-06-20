#!/usr/bin/env python3
"""Locked final protocol constants for the joint ADMET benchmark.

The values in this module are backend-neutral unless explicitly grouped under
``mc_dropout`` or ``deep_ensemble``.  Keep this file lightweight so both final
backend entrypoints can import it without pulling in training dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any


DATASET_NAME = "OpenADMET ExpansionRx"
DATASET_TRAIN = "openadmet/openadmet-expansionrx-challenge-train-data"
DATASET_TEASER = "openadmet/openadmet-expansionrx-challenge-teaser"
TASK_TYPE = "independent regression"

DEFAULT_SPLIT_MODE = "cluster"
DEFAULT_SEEDS = tuple(range(10))
VAL_FRAC = 0.12
TEST_FRAC = 0.20

FP_TYPE = "ECFP4"
FP_BITS = 2048
FP_RADIUS = 2
FP_CHIRALITY = True
SVD_DIM = 64
CLUSTER_ALGORITHM = "MiniBatchKMeans"
CLUSTER_SEED = 0
CLUSTER_MIN_K = 10
CLUSTER_MAX_K = 200

DEFAULT_INITIAL_SIZE = 200
DEFAULT_ACQ_SIZE = 48
DEFAULT_MAX_ROUNDS = 10
SHORTLIST_MULTIPLIER = 10

# Matches the existing MC-Dropout paper-mode defaults in code/mc-dropout/mc-*.py.
DEFAULT_MC_PASSES_ACQ = 96
DEFAULT_MC_PASSES_VAL = 128
DEFAULT_MC_PASSES_TEST = 128
DEFAULT_MC_PASSES_EVAL = DEFAULT_MC_PASSES_TEST

DEEP_ENSEMBLE_SIZE = 5
SMOKE_ENSEMBLE_SIZE = 2

# ---------------------------------------------------------------------------
# Warm-start invariant
# ---------------------------------------------------------------------------
# MC-Dropout verified behavior (code/mc-dropout/mc-logd.py and siblings):
#   - One BayesianGNN model is created once before round 0.
#   - Initial training runs `epochs_initial` epochs.
#   - After each acquisition round the optimizer is re-initialized (fresh
#     AdamW/Adam) but the *same model weights* are continued — the best
#     validation checkpoint from round r is the starting point for round r+1.
#   - Fine-tuning runs `epochs_finetune` (scaled by labeled set size).
#   - warm_start=True is explicit in accuracy_config().
#
# Deep Ensemble must match this behavior member-by-member:
#   - M independent members, each cold-started from a different random seed
#     before round 0.
#   - Each member independently warm-starts across rounds (best val checkpoint
#     from member m, round r  →  starting point for member m, round r+1).
#   - Members do NOT share state; each has its own independent warm-start
#     trajectory.
#   - Each member gets a fresh optimizer each round (same schedule as MC-
#     Dropout).
#   - The finetune epoch budget per member matches MC-Dropout's finetune
#     budget for the same labeled-set size.
#   - Inference after each round's fine-tuning is deterministic (eval() +
#     no_grad) for all members.
WARM_START = True  # both backends; deep ensemble applies per-member

# Training epochs (match paper-mode MC-Dropout defaults).
EPOCHS_INITIAL = 140
EPOCHS_FINETUNE = 70
PATIENCE_INITIAL = 18
PATIENCE_FINETUNE_FACTOR = 2  # MC-Dropout uses max(8, patience // 2)

# ---------------------------------------------------------------------------
# Deterministic member-seed formula
# ---------------------------------------------------------------------------
# For experiment seed s and ensemble member index m (0-based):
#   member_seed = 100000 * s + 1009 * m + 17
# This must seed: Python random, NumPy, PyTorch CPU, PyTorch CUDA,
# and the DataLoader generator where shuffling matters.
_MEMBER_SEED_BASE = 100000
_MEMBER_SEED_STEP = 1009
_MEMBER_SEED_OFFSET = 17


def member_seed(experiment_seed: int, member_index: int) -> int:
    """Return the deterministic seed for ensemble member *member_index* under
    experiment seed *experiment_seed*.

    Seeds Python ``random``, NumPy, PyTorch CPU, PyTorch CUDA, and the
    DataLoader generator.  This formula is part of the locked protocol and
    must not change between MC-Dropout and Deep Ensemble runs.
    """
    return (
        _MEMBER_SEED_BASE * int(experiment_seed)
        + _MEMBER_SEED_STEP * int(member_index)
        + _MEMBER_SEED_OFFSET
    )


def member_seeds_for_experiment(
    experiment_seed: int, ensemble_size: int
) -> tuple[int, ...]:
    """Return the full tuple of member seeds for one experiment run."""
    return tuple(
        member_seed(experiment_seed, m) for m in range(int(ensemble_size))
    )

DEFAULT_TARGET_COVERAGE = 0.95
MAX_CONFORMAL_BINS = 4
MIN_CONFORMAL_BIN_SIZE = 12
CONFORMAL_FALLBACK = "global"
DEFAULT_CALIB_BINS = MAX_CONFORMAL_BINS
DEFAULT_CALIB_MIN_BIN = MIN_CONFORMAL_BIN_SIZE

MC_DROPOUT_FINAL_ROOT = "out_mc_dropout_final"
DEEP_ENSEMBLE_FINAL_ROOT = "out_ensemble_final"
FINAL_SPLIT_ROOT = "outputs_splits_final"

BACKEND_OUTPUT_ROOTS = MappingProxyType(
    {
        "mc_dropout": MC_DROPOUT_FINAL_ROOT,
        "deep_ensemble": DEEP_ENSEMBLE_FINAL_ROOT,
    }
)

MAIN_ACQ_METHODS = (
    "random",
    "epistemic",
    "noiseaware",
    "covdrop",
    "batchbald",
    "badge",
    "coreset",
)


@dataclass(frozen=True)
class EndpointSpec:
    """One endpoint's locked protocol settings and dataset aliases."""

    label: str
    script: str
    aliases: tuple[str, ...] = ()
    initial_size: int = DEFAULT_INITIAL_SIZE
    target_transform: str = "identity"
    calibration: str = "picp_original_mondrian"
    dropout: float = 0.20
    effective_initial_rule: str = "min_requested_train_pool"


ENDPOINT_SPECS: tuple[EndpointSpec, ...] = (
    EndpointSpec("LogD", "mc-logd.py", target_transform="identity"),
    EndpointSpec("KSOL", "mc-ksol.py", target_transform="identity"),
    EndpointSpec("HLM CLint", "mc-hlm.py", target_transform="yeo_johnson"),
    EndpointSpec("MLM CLint", "mc-mlm.py", target_transform="yeo_johnson"),
    EndpointSpec(
        "Caco-2 Papp A->B",
        "mc-papp.py",
        aliases=("Caco-2 Papp A>B", "Caco-2 Papp A to B", "Caco-2 Permeability Papp A>B"),
        target_transform="identity",
    ),
    EndpointSpec(
        "Caco-2 Permeability Efflux",
        "mc-efflux.py",
        aliases=("Caco-2 Efflux Ratio", "Caco-2 Permeability Efflux Ratio"),
        initial_size=100,
        target_transform="boxcox_shift_or_identity_fallback",
        calibration="ctau_mondrian",
        dropout=0.25,
    ),
    EndpointSpec("MPPB", "mc-mppb.py", target_transform="yeo_johnson"),
    EndpointSpec(
        "MBPB",
        "mc-mbpb.py",
        target_transform="yeo_johnson_bounded_0_100",
    ),
    EndpointSpec(
        "MGMB",
        "mc-mgmb.py",
        target_transform="yeo_johnson",
        effective_initial_rule="mgmb_reserved_pool",
    ),
)


@dataclass(frozen=True)
class AdaptiveConformalConfig:
    """Shared conformal calibration limits used by both backends."""

    target_coverage: float = DEFAULT_TARGET_COVERAGE
    max_bins: int = MAX_CONFORMAL_BINS
    min_bin_size: int = MIN_CONFORMAL_BIN_SIZE
    fallback: str = CONFORMAL_FALLBACK


@dataclass(frozen=True)
class FinalProtocolConfig:
    """Complete backend-neutral final benchmark configuration."""

    dataset: str = DATASET_NAME
    task_type: str = TASK_TYPE
    split_mode: str = DEFAULT_SPLIT_MODE
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    deep_ensemble_size: int = DEEP_ENSEMBLE_SIZE
    mc_passes_acq: int = DEFAULT_MC_PASSES_ACQ
    mc_passes_val: int = DEFAULT_MC_PASSES_VAL
    mc_passes_test: int = DEFAULT_MC_PASSES_TEST
    mc_passes_eval: int = DEFAULT_MC_PASSES_EVAL
    initial_labeled_size: int = DEFAULT_INITIAL_SIZE
    acq_size: int = DEFAULT_ACQ_SIZE
    max_rounds: int = DEFAULT_MAX_ROUNDS
    shortlist_multiplier: int = SHORTLIST_MULTIPLIER
    target_coverage: float = DEFAULT_TARGET_COVERAGE
    conformal: AdaptiveConformalConfig = AdaptiveConformalConfig()
    split_root: str = FINAL_SPLIT_ROOT
    mc_dropout_final_root: str = MC_DROPOUT_FINAL_ROOT
    deep_ensemble_final_root: str = DEEP_ENSEMBLE_FINAL_ROOT
    acquisition_methods: tuple[str, ...] = MAIN_ACQ_METHODS
    endpoints: tuple[EndpointSpec, ...] = ENDPOINT_SPECS
    warm_start: bool = WARM_START
    epochs_initial: int = EPOCHS_INITIAL
    epochs_finetune: int = EPOCHS_FINETUNE


FINAL_PROTOCOL = FinalProtocolConfig()


def endpoint_labels() -> tuple[str, ...]:
    """Return endpoint labels in the locked protocol order."""

    return tuple(spec.label for spec in ENDPOINT_SPECS)


def final_output_root(backend: str) -> str:
    """Return the canonical final output root for a backend key."""

    key = str(backend).strip().lower().replace("-", "_")
    if key not in BACKEND_OUTPUT_ROOTS:
        valid = ", ".join(sorted(BACKEND_OUTPUT_ROOTS))
        raise KeyError(f"Unknown backend '{backend}'. Expected one of: {valid}")
    return BACKEND_OUTPUT_ROOTS[key]


def backend_protocol_defaults(backend: str) -> dict[str, Any]:
    """Return metadata defaults that distinguish MC-Dropout from ensembles."""

    key = str(backend).strip().lower().replace("-", "_")
    common: dict[str, Any] = {
        "dataset": DATASET_NAME,
        "task_type": TASK_TYPE,
        "split_mode": DEFAULT_SPLIT_MODE,
        "seeds": list(DEFAULT_SEEDS),
        "target_coverage": DEFAULT_TARGET_COVERAGE,
        "max_conformal_bins": MAX_CONFORMAL_BINS,
        "min_conformal_bin_size": MIN_CONFORMAL_BIN_SIZE,
        "conformal_fallback": CONFORMAL_FALLBACK,
        "initial_labeled_size": DEFAULT_INITIAL_SIZE,
        "acq_size": DEFAULT_ACQ_SIZE,
        "max_rounds": DEFAULT_MAX_ROUNDS,
        "shortlist_multiplier": SHORTLIST_MULTIPLIER,
        "split_root": FINAL_SPLIT_ROOT,
        "out_root": final_output_root(key),
        "warm_start": WARM_START,
        "epochs_initial": EPOCHS_INITIAL,
        "epochs_finetune": EPOCHS_FINETUNE,
    }
    if key == "mc_dropout":
        common.update(
            {
                "backend": "mc_dropout",
                "uncertainty_backend": "mc_dropout",
                "ensemble_size": 0,
                "member_seeds": "NA",
                "mc_passes_acq": DEFAULT_MC_PASSES_ACQ,
                "mc_passes_val": DEFAULT_MC_PASSES_VAL,
                "mc_passes_test": DEFAULT_MC_PASSES_TEST,
                "mc_passes_eval": DEFAULT_MC_PASSES_EVAL,
                # Warm-start: one model persists across rounds; fresh optimizer
                # each round; best-val checkpoint carries forward.
                "warm_start_or_cold_start": "warm_start",
                "warm_start_scope": "single_model",
            }
        )
    elif key == "deep_ensemble":
        common.update(
            {
                "backend": "deep_ensemble",
                "uncertainty_backend": "ensemble",
                "ensemble_size": DEEP_ENSEMBLE_SIZE,
                # member_seeds computed per experiment; placeholder here.
                "member_seeds": "computed_per_experiment",
                "mc_passes_acq": 0,
                "mc_passes_val": 0,
                "mc_passes_test": 0,
                "mc_passes_eval": 0,
                # Warm-start: each member independently warm-starts across
                # rounds using its own per-member best-val checkpoint.
                # Members never share state. Fresh optimizer per member per
                # round. Finetune budget matches MC-Dropout.
                "warm_start_or_cold_start": "warm_start",
                "warm_start_scope": "per_member_independent",
            }
        )
    else:
        final_output_root(key)
    return common


def final_protocol_dict() -> dict[str, Any]:
    """Serialize the locked final protocol to plain Python containers."""

    protocol = asdict(FINAL_PROTOCOL)
    protocol["endpoints"] = [asdict(spec) for spec in ENDPOINT_SPECS]
    protocol["backend_output_roots"] = dict(BACKEND_OUTPUT_ROOTS)
    return protocol

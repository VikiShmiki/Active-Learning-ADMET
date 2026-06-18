#!/usr/bin/env python3
"""Deep Ensemble training and AL configuration.

Mirrors accuracy_config() from code/mc-dropout/mc-*.py with ensemble-specific
defaults. Protocol-matched values are imported from final_protocol.py.

The intended scientific difference from MC-Dropout is the uncertainty backend:
  MC-Dropout: stochastic dropout inference from one model
  Deep Ensemble: deterministic eval() inference from M independently initialized members
"""
from __future__ import annotations

from typing import Any

from final_protocol import (
    DEFAULT_ACQ_SIZE,
    DEFAULT_CALIB_BINS,
    DEFAULT_CALIB_MIN_BIN,
    DEFAULT_MAX_ROUNDS,
    DEFAULT_SPLIT_MODE,
    DEFAULT_TARGET_COVERAGE,
    DEEP_ENSEMBLE_FINAL_ROOT,
    DEEP_ENSEMBLE_SIZE,
    EPOCHS_FINETUNE,
    EPOCHS_INITIAL,
    PATIENCE_FINETUNE_FACTOR,
    PATIENCE_INITIAL,
    SHORTLIST_MULTIPLIER,
    SMOKE_ENSEMBLE_SIZE,
)


def ensemble_accuracy_config(mode: str = "paper") -> dict[str, Any]:
    """Return the Deep Ensemble training/AL configuration dict.

    Keys mirror accuracy_config() in mc-dropout/mc-*.py for protocol
    compatibility.  Ensemble-specific keys replace MC-Dropout-specific ones:
      - ``ensemble_size`` replaces MC pass counts
      - ``mc_passes_*`` are set to 0 (not applicable for Deep Ensemble)
      - ``backend`` and ``uncertainty_backend`` carry metadata

    Mode ``fast`` reduces ensemble_size to SMOKE_ENSEMBLE_SIZE (2) and
    shortens training budgets for CPU smoke tests.
    """
    cfg: dict[str, Any] = dict(
        # --- Backend identity ---
        backend="deep_ensemble",
        uncertainty_backend="ensemble",
        ensemble_size=DEEP_ENSEMBLE_SIZE,
        mc_passes_acq=0,   # not applicable; ensemble uses eval() inference
        mc_passes_val=0,
        mc_passes_test=0,
        mc_passes_eval=0,
        # --- Architecture (matches BayesianGNN in mc-dropout scripts) ---
        use_pretrained=False,
        compile_model=False,
        hidden_dim=256,
        gnn_layers=4,
        dropout=0.20,  # training regularization only; INACTIVE during eval() inference
        # --- Optimization (matches MC-Dropout paper mode) ---
        lr=3e-4,
        weight_decay=2e-4,
        optimizer="adamw",
        batch_size_train=32,
        batch_size_eval=128,
        epochs_initial=EPOCHS_INITIAL,    # 140
        epochs_finetune=EPOCHS_FINETUNE,  # 70
        patience=PATIENCE_INITIAL,         # 18
        grad_clip=1.0,
        heteroscedastic=True,
        coreset_weighted=True,
        # --- Active learning schedule (matches MC-Dropout) ---
        acq_size=DEFAULT_ACQ_SIZE,              # 48
        max_rounds=DEFAULT_MAX_ROUNDS,          # 10
        acq_pool_fraction=1.0,
        shortlist_multiplier=SHORTLIST_MULTIPLIER,  # 10
        acq_screen_T=8,
        # --- Calibration (matches MC-Dropout) ---
        calibration="picp_original_mondrian",
        target_coverage=DEFAULT_TARGET_COVERAGE,  # 0.95
        calib_val_margin=0.00,
        calib_bins=DEFAULT_CALIB_BINS,       # 4
        calib_min_bin=DEFAULT_CALIB_MIN_BIN, # 12
        c_lo=1e-3,
        c_hi=32.0,
        calib_safety_mult=1.10,  # used only for ctau calibration (efflux)
        # --- Warm-start (matches MC-Dropout per-member) ---
        warm_start=True,
        # --- Misc ---
        log_uncert_hist=True,
        seeds=list(range(10)),
        split_mode=DEFAULT_SPLIT_MODE,
        cluster_seed=0,
        cluster_svd_dim=64,
        cluster_min_k=10,
        cluster_max_k=200,
        chemb_batch=64,
        loader_workers=0,
        out_root=DEEP_ENSEMBLE_FINAL_ROOT,
    )
    if mode == "fast":
        cfg.update(
            ensemble_size=SMOKE_ENSEMBLE_SIZE,  # 2
            hidden_dim=192,
            gnn_layers=3,
            lr=4e-4,
            weight_decay=1e-4,
            batch_size_train=48,
            batch_size_eval=256,
            epochs_initial=70,
            epochs_finetune=35,
            patience=10,
            acq_size=32,
            max_rounds=6,
            acq_screen_T=4,
            calib_bins=3,
            calib_min_bin=8,
            seeds=[0],
            log_uncert_hist=False,
        )
    elif mode == "full":
        cfg.update(
            ensemble_size=DEEP_ENSEMBLE_SIZE,  # 5
            batch_size_train=32,
            batch_size_eval=128,
            epochs_initial=170,
            epochs_finetune=90,
            patience=22,
            acq_screen_T=16,
            shortlist_multiplier=12,
            seeds=list(range(10)),
            log_uncert_hist=True,
        )
    return cfg


def epochs_for_round(
    n_labeled: int, cfg: dict[str, Any], is_initial: bool = False
) -> int:
    """Epoch budget for the given labeled-set size.

    Matches epochs_for_round() in mc-dropout/mc-*.py so that training budgets
    are protocol-matched across backends.
    """
    if is_initial:
        return int(cfg["epochs_initial"])
    e = float(cfg["epochs_finetune"])
    if n_labeled < 200:
        return max(60, int(e))
    if n_labeled < 400:
        return max(70, int(e * 1.10))
    if n_labeled < 600:
        return max(80, int(e * 1.25))
    return max(90, int(e * 1.40))


def finetune_patience(cfg: dict[str, Any]) -> int:
    """Fine-tuning patience per round.

    Matches MC-Dropout's ``max(8, patience // 2)`` formula.
    """
    return max(8, int(cfg["patience"] // PATIENCE_FINETUNE_FACTOR))

#!/usr/bin/env python3
"""MC-Dropout training and AL configuration.

Mirrors ensemble_config.py but for MC-Dropout. Protocol-matched values must
remain consistent with accuracy_config() in the legacy endpoint scripts
(code/mc-dropout/mc-*.py) and with the final_protocol constants.

MC-Dropout-specific differences from Deep Ensemble config:
  - mc_passes_acq/val/test are nonzero (stochastic inference).
  - ensemble_size = 0 (one model per run, not M members).
  - member_seeds = "NA".
  - uncertainty_backend = "mc_dropout".
"""
from __future__ import annotations

from typing import Any


def accuracy_config(mode: str = "paper") -> dict[str, Any]:
    """Return MC-Dropout training/AL configuration dict.

    Values are protocol-matched to the legacy mc-*.py accuracy_config()
    functions. Keys mirror ensemble_accuracy_config() for compatibility.
    """
    cfg: dict[str, Any] = dict(
        # --- Backend identity ---
        backend="mc_dropout",
        uncertainty_backend="mc_dropout",
        ensemble_size=0,
        member_seeds="NA",
        mc_passes_acq=96,
        mc_passes_val=128,
        mc_passes_test=128,
        mc_passes_eval=128,
        # --- Architecture (BayesianGNN) ---
        use_pretrained=False,
        compile_model=False,
        hidden_dim=256,
        gnn_layers=4,
        dropout=0.20,        # per-endpoint override via EndpointSpec.dropout
        # --- Optimization ---
        lr=3e-4,
        weight_decay=2e-4,
        optimizer="adamw",
        batch_size_train=32,
        batch_size_eval=128,
        epochs_initial=140,
        epochs_finetune=70,
        patience=18,
        grad_clip=1.0,
        heteroscedastic=True,
        coreset_weighted=True,
        # --- Active learning schedule ---
        acq_size=48,
        max_rounds=10,
        acq_pool_fraction=1.0,
        shortlist_multiplier=10,
        acq_screen_T=8,
        # --- Calibration ---
        calibration="picp_original_mondrian",
        target_coverage=0.95,
        calib_val_margin=0.00,
        calib_bins=4,
        calib_min_bin=12,
        c_lo=1e-3,
        c_hi=32.0,
        calib_safety_mult=1.10,  # used only for ctau calibration (efflux)
        # --- Warm-start (one model persists across rounds) ---
        warm_start=True,
        # --- Misc ---
        log_uncert_hist=True,
        seeds=list(range(10)),
        split_mode="cluster",
        cluster_seed=0,
        cluster_svd_dim=64,
        cluster_min_k=10,
        cluster_max_k=200,
        chemb_batch=64,
        loader_workers=0,
    )
    if mode == "fast":
        cfg.update(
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
            mc_passes_acq=48,
            mc_passes_val=64,
            mc_passes_test=64,
            mc_passes_eval=64,
            acq_screen_T=4,
            calib_bins=3,
            calib_min_bin=8,
            seeds=[0],
            log_uncert_hist=False,
        )
    elif mode == "full":
        cfg.update(
            batch_size_train=32,
            batch_size_eval=128,
            epochs_initial=170,
            epochs_finetune=90,
            patience=22,
            mc_passes_acq=128,
            mc_passes_val=256,
            mc_passes_test=256,
            mc_passes_eval=256,
            acq_screen_T=16,
            shortlist_multiplier=12,
            seeds=list(range(10)),
            log_uncert_hist=True,
        )
    return cfg


def epochs_for_round(n_labeled: int, cfg: dict[str, Any], is_initial: bool = False) -> int:
    """Epoch budget matching legacy mc-*.py epochs_for_round()."""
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
    """Fine-tuning patience — matches MC-Dropout legacy max(8, patience // 2)."""
    return max(8, int(cfg["patience"] // 2))

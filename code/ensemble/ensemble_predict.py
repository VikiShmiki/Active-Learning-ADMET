#!/usr/bin/env python3
"""Ensemble prediction aggregation and backend metadata for the Deep Ensemble.

Aggregates M member (mu, log_var) predictions using the population mixture
variance form specified in AGENTS.md:

  member_var_m    = exp(log_var_m)
  pred_mean_t     = mean_m(mu_m)
  epistemic_var_t = mean_m((mu_m - pred_mean_t)^2)   # population variance
  aleatoric_var_t = mean_m(member_var_m)
  total_var_t     = epistemic_var_t + aleatoric_var_t
  mutual_info     = 0.5 * log1p(epistemic_var_t / max(aleatoric_var_t, eps))

All quantities are in transformed target space.  Inverse-transform to original
units before reporting metrics.

Backend metadata always uses 0 for non-applicable MC pass fields
(mc_passes_acq, mc_passes_eval).  Never misrepresent ensemble members as
MC passes or MC passes as ensemble members.

Source reference: AGENTS.md "Deep Ensemble uncertainty equations";
convention check: mc-dropout/mc-logd.py line 445 uses .var(axis=0) (ddof=0).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from final_protocol import backend_protocol_defaults, member_seeds_for_experiment

if TYPE_CHECKING:
    from train_deep_ensemble import EnsembleGNN
    from torch_geometric.loader import DataLoader

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Core aggregation — pure NumPy, no torch dependency
# ---------------------------------------------------------------------------

def aggregate_ensemble_predictions(
    mus: Sequence[np.ndarray],
    log_vars: Sequence[np.ndarray],
    eps: float = _EPS,
) -> dict[str, np.ndarray]:
    """Aggregate M member predictions into ensemble uncertainty estimates.

    Parameters
    ----------
    mus:
        Length-M list of 1-D float64 arrays of shape (N,), each the mean
        prediction of one ensemble member in transformed target space.
    log_vars:
        Length-M list of 1-D float64 arrays of shape (N,), each the
        log-variance prediction of one member.  Values are clamped to
        [-10, 5] here if not already clamped by the model.
    eps:
        Small constant to protect against zero aleatoric variance in the
        mutual-information denominator.

    Returns
    -------
    dict with float64 numpy arrays of shape (N,):
        pred_mean_t   — ensemble predictive mean
        epistemic_var — population variance of member means
        aleatoric_var — mean of per-member predictive variances
        total_var     — epistemic_var + aleatoric_var
        mutual_info   — 0.5 * log1p(epistemic_var / max(aleatoric_var, eps))
    """
    M = len(mus)
    if M == 0:
        raise ValueError("mus must contain at least one member prediction.")
    if len(log_vars) != M:
        raise ValueError(
            f"mus and log_vars must have equal length; got {M} vs {len(log_vars)}."
        )

    # Stack to (M, N).
    mu_mat = np.stack([np.asarray(m, dtype=np.float64) for m in mus], axis=0)
    lv_mat = np.stack([np.asarray(lv, dtype=np.float64) for lv in log_vars], axis=0)
    lv_mat = np.clip(lv_mat, -10.0, 5.0)

    # Predictive mean (N,).
    pred_mean_t = mu_mat.mean(axis=0)

    # Epistemic: population variance of member means (ddof=0, matches mc-logd.py).
    epistemic_var = np.mean((mu_mat - pred_mean_t[np.newaxis, :]) ** 2, axis=0)

    # Aleatoric: mean of per-member predictive variances.
    aleatoric_var = np.exp(lv_mat).mean(axis=0)

    # Total predictive variance.
    total_var = epistemic_var + aleatoric_var

    # Mutual-information proxy.
    mutual_info = 0.5 * np.log1p(epistemic_var / np.maximum(aleatoric_var, eps))

    # Nan/inf guards — mirror mc-logd.py lines 453-457.
    epistemic_var = np.nan_to_num(epistemic_var, nan=0.0,   posinf=1e3, neginf=0.0)
    aleatoric_var = np.nan_to_num(aleatoric_var, nan=1e-3,  posinf=1e3, neginf=1e-3)
    total_var     = np.nan_to_num(total_var,     nan=1e-3,  posinf=1e3, neginf=1e-3)
    mutual_info   = np.nan_to_num(mutual_info,   nan=0.0,   posinf=0.0, neginf=0.0)
    pred_mean_t   = np.nan_to_num(pred_mean_t,   nan=0.0,   posinf=0.0, neginf=0.0)

    return {
        "pred_mean_t": pred_mean_t,
        "epistemic_var": epistemic_var,
        "aleatoric_var": aleatoric_var,
        "total_var": total_var,
        "mutual_info": mutual_info,
    }


# ---------------------------------------------------------------------------
# High-level predict_ensemble — requires torch + torch_geometric
# ---------------------------------------------------------------------------

def predict_ensemble(
    members: list[tuple["EnsembleGNN", int]],
    data_loader: "DataLoader",
    device: str,
) -> tuple[dict[str, np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Run deterministic inference for all members and aggregate.

    Parameters
    ----------
    members:
        List of (model, member_seed) tuples as returned by
        build_ensemble_members().  Each model is put into eval() mode
        by predict_member_deterministic; dropout is INACTIVE.
    data_loader:
        DataLoader over the molecules to score.
    device:
        "cpu" or "cuda".

    Returns
    -------
    aggregated:
        Dict from aggregate_ensemble_predictions().
    all_mus:
        List of M per-member mu arrays (transformed space).
    all_log_vars:
        List of M per-member log_var arrays.
    """
    from train_deep_ensemble import predict_member_deterministic

    all_mus: list[np.ndarray] = []
    all_log_vars: list[np.ndarray] = []
    for model, _seed in members:
        mu, log_var = predict_member_deterministic(model, data_loader, device)
        all_mus.append(mu)
        all_log_vars.append(log_var)

    aggregated = aggregate_ensemble_predictions(all_mus, all_log_vars)
    return aggregated, all_mus, all_log_vars


# ---------------------------------------------------------------------------
# Backend metadata
# ---------------------------------------------------------------------------

def ensemble_backend_metadata(
    experiment_seed: int,
    ensemble_size: int,
    member_seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Return backend metadata dict for one Deep Ensemble run.

    mc_passes_acq and mc_passes_eval are always 0 — Deep Ensemble uses
    deterministic eval() inference; there are no stochastic MC passes.
    Never misrepresent ensemble members as MC passes.

    Parameters
    ----------
    experiment_seed:
        The AL experiment seed (outer loop seed, 0-9 for final runs).
    ensemble_size:
        Number of ensemble members (M).
    member_seeds:
        Optional explicit list of member seeds.  If None, computed via
        member_seeds_for_experiment(experiment_seed, ensemble_size).
    """
    if member_seeds is None:
        member_seeds = list(member_seeds_for_experiment(experiment_seed, ensemble_size))

    defaults = backend_protocol_defaults("deep_ensemble")
    return {
        "backend": defaults["backend"],                        # "deep_ensemble"
        "uncertainty_backend": defaults["uncertainty_backend"], # "ensemble"
        "ensemble_size": int(ensemble_size),
        "member_seeds": list(int(s) for s in member_seeds),
        "mc_passes_acq": 0,   # not applicable; 0 not NA to keep numeric dtype
        "mc_passes_eval": 0,  # not applicable
    }


# ---------------------------------------------------------------------------
# Prediction record builder — assembles the full per-molecule schema
# ---------------------------------------------------------------------------

def build_prediction_record(
    *,
    aggregated: dict[str, np.ndarray],
    meta: dict[str, Any],
    n: int,
    seed: int,
    endpoint: str,
    method: str,
    round_idx: int,
    labeled_count: int,
    test_idx: np.ndarray,
    smiles: Sequence[str],
    y_true: np.ndarray,
    y_true_t: np.ndarray,
    y_pred: np.ndarray,
    lower_t: np.ndarray,
    upper_t: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    interval_var_t: np.ndarray,
    covered: np.ndarray,
    calibration_mode: str,
) -> dict[str, Any]:
    """Build a per-molecule prediction record compatible with the MC-Dropout schema.

    All array inputs must be shape (n,).  Column order matches the required
    prediction columns in AGENTS.md.

    Calibration (lower/upper bounds, interval_var_t, covered) must be computed
    by the caller using validation-only conformal calibration before calling
    this function.
    """
    y_true_f = np.asarray(y_true, dtype=np.float64)
    y_pred_f = np.asarray(y_pred, dtype=np.float64)
    return {
        # Core keys
        "seed":             [int(seed)] * n,
        "endpoint":         [str(endpoint)] * n,
        "backend":          [str(meta["backend"])] * n,
        "method":           [str(method)] * n,
        "round":            [int(round_idx)] * n,
        "labeled":          [int(labeled_count)] * n,
        "test_idx":         np.asarray(test_idx, dtype=np.int64),
        "smiles":           list(smiles),
        # Target values
        "y_true":           y_true_f,
        "y_true_t":         np.asarray(y_true_t, dtype=np.float64),
        # Predictions
        "pred_mean_t":      aggregated["pred_mean_t"],
        "y_pred":           y_pred_f,
        # Calibrated intervals
        "lower_t":          np.asarray(lower_t, dtype=np.float64),
        "upper_t":          np.asarray(upper_t, dtype=np.float64),
        "lower":            np.asarray(lower, dtype=np.float64),
        "upper":            np.asarray(upper, dtype=np.float64),
        # Uncertainty decomposition
        "aleatoric_var":    aggregated["aleatoric_var"],
        "epistemic_var":    aggregated["epistemic_var"],
        "total_var":        aggregated["total_var"],
        "interval_var_t":   np.asarray(interval_var_t, dtype=np.float64),
        "mutual_info":      aggregated["mutual_info"],
        # Error columns
        "covered":          np.asarray(covered, dtype=np.int64),
        "abs_error":        np.abs(y_true_f - y_pred_f),
        "sq_error":         (y_true_f - y_pred_f) ** 2,
        # Calibration metadata
        "calibration_mode": [str(calibration_mode)] * n,
        # Backend metadata (Deep Ensemble: 0 for non-applicable MC pass fields)
        "uncertainty_backend": [str(meta["uncertainty_backend"])] * n,
        "ensemble_size":       [int(meta["ensemble_size"])] * n,
        "member_seeds":        [str(meta["member_seeds"])] * n,
        "mc_passes_acq":       [0] * n,
        "mc_passes_eval":      [0] * n,
    }

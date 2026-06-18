#!/usr/bin/env python3
"""Adaptive validation-only conformal calibration for the Deep Ensemble.

Implements the AGENTS.md adaptive Mondrian conformal protocol:

  max_bins     = 4
  min_bin_size = 12
  fallback     = global conformal calibration

Behavior:
  1. Bin validation molecules by predicted total std (quantile edges).
  2. Require every bin to have >= min_bin_size validation examples.
  3. If any bin is too small, reduce the bin count by one and retry.
  4. If no valid Mondrian binning is possible, fall back to global calibration.
  5. Return a calibrator dict that records the mode and number of bins used.

Calibrator dict format is compatible with the MC-Dropout apply_calibrator_bounds
schema (same "mode" values: "mondrian_c", "global_c").  The dict adds "num_bins"
for metadata; apply_calibrator_bounds ignores unknown keys.

Core bisection logic copied minimally from code/mc-dropout/mc-logd.py lines
514-564 with source attribution; reused to avoid protocol drift.

This module is pure NumPy; it can be imported without torch.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


_C_LO_DEFAULT = 1e-3
_C_HI_DEFAULT = 32.0


# ---------------------------------------------------------------------------
# Bisection helpers  (source: mc-logd.py lines 514-529)
# ---------------------------------------------------------------------------

def _coverage_original(
    y_raw: np.ndarray,
    mean_t: np.ndarray,
    std_t: np.ndarray,
    transformer: Any,
    c: float,
) -> float:
    """Empirical coverage of the symmetric ±c·std_t interval in original units."""
    std_t = np.maximum(std_t, 1e-12)
    lower = transformer.inverse(mean_t - c * std_t)
    upper = transformer.inverse(mean_t + c * std_t)
    return float(np.mean((y_raw >= lower) & (y_raw <= upper))) if len(y_raw) else 0.0


def _solve_c_bisect(
    y_raw: np.ndarray,
    mean_t: np.ndarray,
    std_t: np.ndarray,
    transformer: Any,
    target: float,
    c_lo: float = _C_LO_DEFAULT,
    c_hi: float = _C_HI_DEFAULT,
    max_iter: int = 50,
    tol: float = 1e-3,
) -> float:
    """Binary search for the smallest c achieving target coverage (source: mc-logd.py line 520)."""
    clo, chi = float(c_lo), float(c_hi)
    cmid = 0.5 * (clo + chi)
    for _ in range(int(max_iter)):
        cmid = 0.5 * (clo + chi)
        cov = _coverage_original(y_raw, mean_t, std_t, transformer, cmid)
        if abs(cov - target) <= tol:
            break
        if cov < target:
            clo = cmid
        else:
            chi = cmid
    return float(cmid)


# ---------------------------------------------------------------------------
# Global conformal calibration  (source: mc-logd.py lines 531-533)
# ---------------------------------------------------------------------------

def fit_calibrator_global(
    y_raw: np.ndarray,
    mean_t: np.ndarray,
    std_t: np.ndarray,
    transformer: Any,
    target: float,
    c_lo: float = _C_LO_DEFAULT,
    c_hi: float = _C_HI_DEFAULT,
) -> dict[str, Any]:
    """Fit a single global conformal scaling constant c.

    Returns a calibrator dict with mode="global_c", c, num_bins=0.
    """
    c = _solve_c_bisect(y_raw, mean_t, std_t, transformer, target, c_lo, c_hi)
    return {"mode": "global_c", "c": float(c), "num_bins": 0}


# ---------------------------------------------------------------------------
# CT-tau conformal calibration  (Caco-2 Efflux protocol)
# ---------------------------------------------------------------------------

def _finite_conformal_q_level(n: int, target: float) -> float:
    n = int(max(1, n))
    target = float(np.clip(target, 0.0, 0.999999))
    return float(min(1.0, math.ceil((n + 1) * target) / n))


def _quantile_higher(a: np.ndarray, q: float) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    q = float(np.clip(q, 0.0, 1.0))
    try:
        return float(np.quantile(a, q, method="higher"))
    except TypeError:
        return float(np.quantile(a, q, interpolation="higher"))


def fit_calibrator_ctau_global(
    y_raw: np.ndarray,
    mean_t: np.ndarray,
    std_t: np.ndarray,
    transformer: Any,
    target: float,
    safety_mult: float = 1.0,
) -> dict[str, Any]:
    """Fit global CT-tau calibration used by the Efflux endpoint."""
    y_raw = np.asarray(y_raw, dtype=np.float64).reshape(-1)
    mean_t = np.asarray(mean_t, dtype=np.float64).reshape(-1)
    std_t = np.maximum(np.asarray(std_t, dtype=np.float64).reshape(-1), 1e-12)
    y_t = transformer.transform(y_raw)
    abs_resid = np.abs(y_t - mean_t)
    m = np.isfinite(abs_resid) & np.isfinite(std_t) & (std_t > 0)
    if not np.any(m):
        return {"mode": "global_ctau", "c": 1.0, "tau": 0.0, "num_bins": 0}

    abs_r, std_m = abs_resid[m], std_t[m]
    qlvl = _finite_conformal_q_level(len(abs_r), target)
    ratio = abs_r / (std_m + 1e-12)
    c = _quantile_higher(ratio, qlvl)
    if not np.isfinite(c) or c <= 0:
        c = 1.0

    need = np.sqrt(np.maximum(0.0, abs_r ** 2 - (c * std_m) ** 2))
    tau = _quantile_higher(need, qlvl)
    if not np.isfinite(tau) or tau < 0:
        tau = 0.0

    safety = float(safety_mult)
    return {
        "mode": "global_ctau",
        "c": float(c * safety),
        "tau": float(tau * safety),
        "num_bins": 0,
    }


def fit_calibrator_ctau_mondrian(
    y_raw: np.ndarray,
    mean_t: np.ndarray,
    std_t: np.ndarray,
    transformer: Any,
    target: float,
    bins: int = 4,
    min_bin: int = 12,
    safety_mult: float = 1.0,
) -> dict[str, Any]:
    """Fit Mondrian CT-tau calibration used by the Efflux endpoint."""
    y_raw = np.asarray(y_raw, dtype=np.float64).reshape(-1)
    mean_t = np.asarray(mean_t, dtype=np.float64).reshape(-1)
    std_t = np.maximum(np.asarray(std_t, dtype=np.float64).reshape(-1), 1e-12)
    y_t = transformer.transform(y_raw)
    abs_resid = np.abs(y_t - mean_t)
    m = np.isfinite(abs_resid) & np.isfinite(std_t) & (std_t > 0)
    if not np.any(m):
        return fit_calibrator_ctau_global(
            y_raw, mean_t, std_t, transformer, target, safety_mult=safety_mult
        )

    std_m, abs_r_m = std_t[m], abs_resid[m]
    bins = int(max(2, bins))
    edges = np.array(np.quantile(std_m, np.linspace(0, 1, bins + 1)), dtype=np.float64)
    edges = np.maximum.accumulate(edges)
    cs: list[float] = []
    taus: list[float] = []
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        idx = (
            np.where((std_m >= lo) & (std_m < hi))[0]
            if b < bins - 1
            else np.where((std_m >= lo) & (std_m <= hi))[0]
        )
        if len(idx) < int(min_bin):
            return fit_calibrator_ctau_global(
                y_raw, mean_t, std_t, transformer, target, safety_mult=safety_mult
            )
        abs_r_b, s_b = abs_r_m[idx], std_m[idx]
        qlvl = _finite_conformal_q_level(len(abs_r_b), target)
        ratio = abs_r_b / (s_b + 1e-12)
        c_b = _quantile_higher(ratio, qlvl)
        if not np.isfinite(c_b) or c_b <= 0:
            c_b = 1.0
        need = np.sqrt(np.maximum(0.0, abs_r_b ** 2 - (c_b * s_b) ** 2))
        tau_b = _quantile_higher(need, qlvl)
        if not np.isfinite(tau_b) or tau_b < 0:
            tau_b = 0.0
        cs.append(float(c_b))
        taus.append(float(tau_b))

    safety = float(safety_mult)
    return {
        "mode": "mondrian_ctau",
        "edges": edges,
        "c_bins": np.array(cs, dtype=np.float64) * safety,
        "tau_bins": np.array(taus, dtype=np.float64) * safety,
        "num_bins": int(bins),
    }


# ---------------------------------------------------------------------------
# Adaptive Mondrian conformal calibration  (AGENTS.md spec)
# ---------------------------------------------------------------------------

def _try_mondrian_bins(
    y_raw: np.ndarray,
    mean_t: np.ndarray,
    std_t: np.ndarray,
    transformer: Any,
    target: float,
    n_bins: int,
    min_bin: int,
    c_lo: float,
    c_hi: float,
) -> dict[str, Any] | None:
    """Try fitting a Mondrian calibrator with exactly n_bins bins.

    Returns a calibrator dict on success; None if any bin has < min_bin examples.
    Bins are defined by quantile edges of std_t (validation predicted std).
    """
    std_t = np.maximum(std_t, 1e-12)
    edges = np.array(
        np.quantile(std_t, np.linspace(0, 1, int(n_bins) + 1)), dtype=np.float64
    )
    cs = []
    for b in range(int(n_bins)):
        lo, hi = edges[b], edges[b + 1]
        if b < int(n_bins) - 1:
            idx = np.where((std_t >= lo) & (std_t < hi))[0]
        else:
            idx = np.where((std_t >= lo) & (std_t <= hi))[0]
        if len(idx) < int(min_bin):
            return None
        cs.append(float(_solve_c_bisect(
            y_raw[idx], mean_t[idx], std_t[idx], transformer, target, c_lo, c_hi,
        )))
    return {
        "mode": "mondrian_c",
        "edges": edges,
        "c_bins": np.array(cs, dtype=np.float64),
        "num_bins": int(n_bins),
    }


def fit_calibrator_adaptive_mondrian(
    y_raw: np.ndarray,
    mean_t: np.ndarray,
    std_t: np.ndarray,
    transformer: Any,
    target: float,
    max_bins: int = 4,
    min_bin: int = 12,
    c_lo: float = _C_LO_DEFAULT,
    c_hi: float = _C_HI_DEFAULT,
) -> dict[str, Any]:
    """Adaptive Mondrian conformal calibration per AGENTS.md.

    Tries bin counts from max_bins down to 1.  Falls back to global
    conformal calibration if no valid Mondrian binning is possible.

    MC-Dropout's fit_calibrator_original_mondrian (mc-logd.py line 535) tries
    only one bin count before falling back.  This function additionally reduces
    the bin count before giving up, matching the AGENTS.md adaptive spec.

    Parameters
    ----------
    y_raw:
        Validation labels in original units, shape (N,).
    mean_t:
        Ensemble predictive mean on validation in transformed space, shape (N,).
    std_t:
        Predicted total std in transformed space (sqrt(total_var)), shape (N,).
    transformer:
        Object with ``inverse(z: np.ndarray) -> np.ndarray`` converting
        transformed-space values to original units.
    target:
        Target conformal coverage (e.g. 0.95 or 0.95 + val_margin).
    max_bins:
        Maximum Mondrian bins to attempt (default 4).
    min_bin:
        Minimum validation examples required per bin (default 12).
    c_lo, c_hi:
        Bisection search range for the scaling constant c.

    Returns
    -------
    Calibrator dict:
        mode    — "mondrian_c" or "global_c"
        num_bins — bins used (0 for global)
        For "mondrian_c": edges (array), c_bins (array)
        For "global_c":   c (float)
    """
    for n_bins in range(int(max_bins), 0, -1):
        cal = _try_mondrian_bins(
            y_raw, mean_t, std_t, transformer, target,
            n_bins=n_bins, min_bin=min_bin, c_lo=c_lo, c_hi=c_hi,
        )
        if cal is not None:
            return cal
    return fit_calibrator_global(y_raw, mean_t, std_t, transformer, target, c_lo, c_hi)


# ---------------------------------------------------------------------------
# Apply calibrator to produce prediction intervals  (source: mc-logd.py 548-564)
# ---------------------------------------------------------------------------

def apply_calibrator_bounds(
    mean_t: np.ndarray,
    total_var: np.ndarray,
    calibrator: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply a fitted calibrator to produce (lower_t, upper_t, interval_var_t).

    Compatible with the MC-Dropout schema (same mode keys, same formula).
    Source: mc-logd.py lines 548-564 (copied minimally for protocol match).

    Parameters
    ----------
    mean_t:
        Predictive mean in transformed space, shape (N,).
    total_var:
        Total predictive variance in transformed space, shape (N,).
    calibrator:
        Dict returned by fit_calibrator_adaptive_mondrian or fit_calibrator_global.

    Returns
    -------
    lower_t, upper_t:
        Calibrated interval bounds in transformed space.
    interval_var_t:
        Scaled variance corresponding to each interval (c^2 * total_var).
    """
    std_t = np.sqrt(np.maximum(total_var, 1e-12))
    if calibrator["mode"] == "global_c":
        c = float(calibrator["c"])
        return (
            mean_t - c * std_t,
            mean_t + c * std_t,
            (c ** 2) * np.maximum(total_var, 1e-12),
        )
    if calibrator["mode"] == "mondrian_c":
        edges = calibrator["edges"]
        c_bins = calibrator["c_bins"]
        c_vec = np.zeros_like(std_t)
        for b in range(len(c_bins)):
            lo, hi = edges[b], edges[b + 1]
            if b < len(c_bins) - 1:
                m = (std_t >= lo) & (std_t < hi)
            else:
                m = (std_t >= lo) & (std_t <= hi)
            c_vec[m] = c_bins[b]
        return (
            mean_t - c_vec * std_t,
            mean_t + c_vec * std_t,
            (c_vec ** 2) * np.maximum(total_var, 1e-12),
        )
    if calibrator["mode"] == "global_ctau":
        c = float(calibrator.get("c", 1.0))
        tau = float(calibrator.get("tau", 0.0))
        half = np.sqrt((c * std_t) ** 2 + tau ** 2)
        half = np.nan_to_num(half, nan=1.0)
        half = np.maximum(half, 1e-12)
        return mean_t - half, mean_t + half, half * half
    if calibrator["mode"] == "mondrian_ctau":
        edges = np.asarray(calibrator["edges"], dtype=np.float64)
        c_bins = np.asarray(calibrator["c_bins"], dtype=np.float64)
        tau_bins = np.asarray(calibrator["tau_bins"], dtype=np.float64)
        default_c = float(np.nanmedian(c_bins)) if np.isfinite(c_bins).any() else 1.0
        default_tau = float(np.nanmedian(tau_bins)) if np.isfinite(tau_bins).any() else 0.0
        c_vec = np.full_like(std_t, default_c)
        tau_vec = np.full_like(std_t, default_tau)
        for b in range(len(c_bins)):
            lo, hi = edges[b], edges[b + 1]
            if b < len(c_bins) - 1:
                m = (std_t >= lo) & (std_t < hi)
            else:
                m = (std_t >= lo) & (std_t <= hi)
            c_vec[m] = c_bins[b]
            tau_vec[m] = tau_bins[b]
        c_vec = np.maximum(np.nan_to_num(c_vec, nan=default_c), 1e-6)
        tau_vec = np.maximum(np.nan_to_num(tau_vec, nan=default_tau), 0.0)
        half = np.sqrt((c_vec * std_t) ** 2 + tau_vec ** 2)
        half = np.nan_to_num(half, nan=1.0)
        half = np.maximum(half, 1e-12)
        return mean_t - half, mean_t + half, half * half
    # scalar_scale fallback (e.g. uncalibrated baseline)
    scale = float(calibrator.get("scale", 1.0))
    var_t = scale * np.maximum(total_var, 1e-12)
    std2 = np.sqrt(var_t)
    return mean_t - std2, mean_t + std2, var_t


# ---------------------------------------------------------------------------
# Metrics in original units  (matches mc-logd.py lines 751-758)
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    pred_mean_t: np.ndarray,
    total_var: np.ndarray,
    y_true_t: np.ndarray,
    target_coverage: float = 0.95,
) -> dict[str, float]:
    """Compute RMSE, MAE, PICP95, AvgIntWidth, ACE95, and stable NLL.

    RMSE, MAE, PICP95, AvgIntWidth, and ACE95 are in original target units.
    NLL is computed in transformed space (where the Gaussian model is defined),
    matching mc-logd.py line 757.

    Parameters
    ----------
    y_true:
        True labels in original units, shape (N,).
    y_pred:
        Predicted means in original units, shape (N,).
    lower, upper:
        Calibrated interval bounds in original units, shape (N,).
    pred_mean_t:
        Predicted mean in transformed space, shape (N,).
    total_var:
        Total predictive variance in transformed space, shape (N,).
    y_true_t:
        True labels in transformed space, shape (N,).
    target_coverage:
        Target coverage used for ACE (default 0.95).

    Returns
    -------
    dict with float values: RMSE, MAE, PICP95, AvgIntWidth, ACE95, NLL.
    NLL is nan if numerically unstable.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    pred_mean_t = np.asarray(pred_mean_t, dtype=np.float64)
    total_var = np.asarray(total_var, dtype=np.float64)
    y_true_t = np.asarray(y_true_t, dtype=np.float64)

    n = len(y_true)
    if n == 0:
        nan = float("nan")
        return dict(RMSE=nan, MAE=nan, PICP95=nan, AvgIntWidth=nan, ACE95=nan, NLL=nan)

    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    picp = float(np.mean((y_true >= lower) & (y_true <= upper)))
    aiw = float(np.mean(upper - lower))
    ace95 = float(abs(picp - float(target_coverage)))

    # NLL in transformed space — guard against zero/nan variance.
    pred_var_t = np.maximum(total_var, 1e-12)
    pred_var_t = np.nan_to_num(pred_var_t, nan=1e-12, posinf=1e3, neginf=1e-12)
    nll_val = float(np.mean(
        0.5 * (np.log(2.0 * math.pi * pred_var_t) + (y_true_t - pred_mean_t) ** 2 / pred_var_t)
    ))
    nll = nll_val if math.isfinite(nll_val) else float("nan")

    return dict(RMSE=rmse, MAE=mae, PICP95=picp, AvgIntWidth=aiw, ACE95=ace95, NLL=nll)


# ---------------------------------------------------------------------------
# High-level: fit calibrator on validation data
# ---------------------------------------------------------------------------

def calibrate_on_validation(
    y_val_raw: np.ndarray,
    mean_val: np.ndarray,
    total_var_val: np.ndarray,
    transformer: Any,
    target_coverage: float = 0.95,
    max_bins: int = 4,
    min_bin: int = 12,
    c_lo: float = _C_LO_DEFAULT,
    c_hi: float = _C_HI_DEFAULT,
    calib_val_margin: float = 0.0,
    calibration_mode: str = "picp_original_mondrian",
    calib_safety_mult: float = 1.0,
) -> dict[str, Any]:
    """Fit the adaptive conformal calibrator on validation data only.

    Never touches the test set.  Returns the fitted calibrator dict for
    use with apply_calibrator_bounds on any subsequent split.

    Parameters
    ----------
    y_val_raw:
        Validation labels in original units.
    mean_val:
        Ensemble predictive mean on validation in transformed space.
    total_var_val:
        Total predictive variance on validation in transformed space.
    transformer:
        Object with ``inverse(z: np.ndarray) -> np.ndarray``.
    target_coverage:
        Nominal coverage target (e.g. 0.95).
    max_bins, min_bin:
        Adaptive Mondrian settings (default 4 bins, 12 min examples).
    c_lo, c_hi:
        Bisection search range.
    calib_val_margin:
        Optional margin added to target_coverage during validation fitting,
        matching the MC-Dropout ``calib_val_margin`` cfg key if set.

    Returns
    -------
    Endpoint-specific calibrator dict.
    """
    std_val = np.sqrt(np.maximum(np.asarray(total_var_val, dtype=np.float64), 1e-12))
    val_target = min(0.999, float(target_coverage) + float(calib_val_margin))
    mode = str(calibration_mode).strip().lower()
    if mode in ("ctau_mondrian", "ctau"):
        return fit_calibrator_ctau_mondrian(
            y_raw=np.asarray(y_val_raw, dtype=np.float64),
            mean_t=np.asarray(mean_val, dtype=np.float64),
            std_t=std_val,
            transformer=transformer,
            target=val_target,
            bins=int(max_bins),
            min_bin=int(min_bin),
            safety_mult=float(calib_safety_mult),
        )
    if mode == "ctau_global":
        return fit_calibrator_ctau_global(
            y_raw=np.asarray(y_val_raw, dtype=np.float64),
            mean_t=np.asarray(mean_val, dtype=np.float64),
            std_t=std_val,
            transformer=transformer,
            target=val_target,
            safety_mult=float(calib_safety_mult),
        )
    return fit_calibrator_adaptive_mondrian(
        y_raw=np.asarray(y_val_raw, dtype=np.float64),
        mean_t=np.asarray(mean_val, dtype=np.float64),
        std_t=std_val,
        transformer=transformer,
        target=val_target,
        max_bins=int(max_bins),
        min_bin=int(min_bin),
        c_lo=float(c_lo),
        c_hi=float(c_hi),
    )

"""Fit and invert the Efflux Box–Cox transform with a linear upper tail."""

from __future__ import annotations

import numpy as np
from scipy.special import boxcox, inv_boxcox
from sklearn.preprocessing import PowerTransformer

EPS = 1e-6


def fit_inverse(initial: np.ndarray, validation: np.ndarray,
                *, fit_labels: np.ndarray | None = None) -> dict:
    """Reuse the original Box–Cox fit and place the upper knot using known labels."""
    known = np.concatenate([initial, validation])
    if len(initial) != 200 or not len(validation) or not np.isfinite(known).all():
        raise ValueError("Expected 200 initial labels and finite validation labels")
    if np.any(known < 0):
        raise ValueError("Efflux ratios must be nonnegative")
    labels = initial if fit_labels is None else fit_labels
    if len(labels) < 3 or not np.isfinite(labels).all() or np.any(labels < 0):
        raise ValueError("Expected finite nonnegative Box–Cox fitting labels")
    shift = EPS if labels.min() == 0.0 else 0.0
    positive = np.maximum(labels + shift, EPS)
    fit = PowerTransformer(method="box-cox").fit(positive.reshape(-1, 1))
    power = float(fit.lambdas_[0])
    train_z = boxcox(positive, power)
    center, scale = float(train_z.mean()), float(train_z.std())
    knot = float(known.max())
    z_knot = float(boxcox(knot + shift, power))
    slope = scale * (knot + shift) ** (1.0 - power)
    if not np.isfinite([center, scale, z_knot, slope]).all() or scale <= 0:
        raise ValueError("Invalid fitted transform or continuation")
    return dict(power=power, shift=shift, center=center, scale=scale, knot=knot,
                z_knot=(z_knot - center) / scale, slope=slope,
                z_floor=(boxcox(max(shift, EPS), power) - center) / scale,
                z_pole=(-1.0 / power - center) / scale if power < 0 else None)


def forward(labels: np.ndarray, fit: dict) -> np.ndarray:
    return (boxcox(np.maximum(labels + fit["shift"], EPS), fit["power"])
            - fit["center"]) / fit["scale"]


def inverse(z: np.ndarray, fit: dict) -> np.ndarray:
    """Invert inside the labeled range, then continue with the tangent at its upper end."""
    z = np.asarray(z, dtype=float)
    interior = np.clip(z, fit["z_floor"], fit["z_knot"])
    y = inv_boxcox(interior * fit["scale"] + fit["center"], fit["power"]) - fit["shift"]
    y = np.where(z <= fit["z_floor"], 0.0, y)
    y += fit["slope"] * np.maximum(z - fit["z_knot"], 0.0)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite inverse prediction")
    return y

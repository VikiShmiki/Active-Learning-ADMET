#!/usr/bin/env python3
"""Replay the matched Efflux evaluation with a tangent above labeled support."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import boxcox, inv_boxcox
from sklearn.preprocessing import PowerTransformer

from similarity_analysis import (
    BACKENDS,
    METHODS,
    MODES,
    infer_effects,
    paired_effects,
    prediction_path,
    summarize_per_seed,
)

ENDPOINT = "Caco-2 Permeability Efflux"
KEYS = ["split_mode", "backend", "endpoint", "seed", "round", "method", "metric"]
LABEL_KEYS = ["test_idx", "smiles", "y_true"]
CAP = 1e6
EPS = 1e-6


def fit_inverse(initial: np.ndarray, validation: np.ndarray) -> dict:
    """Reuse the original Box–Cox fit and place the upper knot using known labels."""
    known = np.concatenate([initial, validation])
    if len(initial) != 200 or not len(validation) or not np.isfinite(known).all():
        raise ValueError("Expected 200 initial labels and finite validation labels")
    if np.any(known < 0):
        raise ValueError("Efflux ratios must be nonnegative")
    shift = EPS if initial.min() == 0.0 else 0.0
    positive = np.maximum(initial + shift, EPS)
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


def original_inverse(z: np.ndarray, fit: dict) -> np.ndarray:
    """Replay the legacy nonfinite fallback and the numerical cap for the audit."""
    z = np.clip(z, -80.0, 80.0)
    positive = inv_boxcox(z * fit["scale"] + fit["center"], fit["power"])
    finite = np.isfinite(positive)
    threshold = np.median(z[finite]) if finite.any() else 0.0
    positive[~finite] = np.where(z[~finite] >= threshold, CAP + fit["shift"], EPS)
    return np.clip(positive, EPS, CAP + fit["shift"]) - fit["shift"]


def replay(run_root: Path, split_root: Path) -> tuple[pd.DataFrame, ...]:
    rows, fits, caps, excursions = [], [], [], []
    for mode, seed in itertools.product(MODES, range(10)):
        split = split_root / mode / f"seed{seed}" / ENDPOINT
        initial = pd.read_csv(split / "initial_labeled.csv").y_true.to_numpy(float)
        validation = pd.read_csv(split / "validation.csv").y_true.to_numpy(float)
        fit = fit_inverse(initial, validation)
        known = np.concatenate([initial, validation])
        np.testing.assert_allclose(inverse(forward(known, fit), fit), known, atol=1e-8)
        fits.append(dict(split_mode=mode, seed=seed, **fit))
        expected = pd.read_csv(split / "test.csv")[LABEL_KEYS].sort_values("test_idx")
        expected = expected.reset_index(drop=True)
        for backend, method, round_idx in itertools.product(BACKENDS, METHODS, range(11)):
            path = prediction_path(run_root, mode, backend, seed, ENDPOINT, method, round_idx)
            frame = pd.read_csv(path).sort_values("test_idx").reset_index(drop=True)
            pd.testing.assert_frame_equal(frame[LABEL_KEYS], expected, check_dtype=False)
            context = dict(split_mode=mode, backend=backend, endpoint=ENDPOINT,
                           seed=seed, round=round_idx, method=method)
            for field, value in {**context, "labeled": 200 + 48 * round_idx}.items():
                if field != "split_mode" and not frame[field].eq(value).all():
                    raise ValueError(f"Unexpected {field}: {path}")
            y = frame.y_true.to_numpy(float)
            z = frame.pred_mean_t.to_numpy(float)
            if not np.isfinite(z).all():
                raise ValueError(f"Nonfinite transformed means: {path}")
            np.testing.assert_allclose(forward(y, fit), frame.y_true_t, atol=1e-8)
            legacy = frame.y_pred.to_numpy(float)
            np.testing.assert_allclose(original_inverse(z, fit), legacy, rtol=1e-7, atol=1e-8)
            replayed = inverse(z, fit)
            interior = (z >= fit["z_floor"]) & (z <= fit["z_knot"])
            np.testing.assert_allclose(replayed[interior], legacy[interior], rtol=1e-7, atol=1e-8)
            err = legacy - y
            replayed_err = replayed - y
            for metric, original, revised in (
                ("RMSE", np.sqrt(np.mean(err**2)), np.sqrt(np.mean(replayed_err**2))),
                ("MAE", np.mean(np.abs(err)), np.mean(np.abs(replayed_err))),
            ):
                rows.append(dict(**context, metric=metric, value=revised, original=original))
            capped = legacy == CAP
            for idx in np.flatnonzero(capped):
                caps.append(dict(**context, test_idx=int(frame.test_idx.iloc[idx]),
                                 n_test=len(y), y_true=y[idx], pred_mean_t=z[idx],
                                 z_pole=fit["z_pole"], original=legacy[idx], replayed=replayed[idx],
                                 squared_error_share=err[idx]**2 / np.sum(err**2),
                                 original_rmse=np.sqrt(np.mean(err**2)),
                                 replayed_rmse=np.sqrt(np.mean(replayed_err**2))))
            excursions.append(dict(**context, n_test=len(y), below_floor=int(sum(z < fit["z_floor"])),
                                   above_knot=int(sum(z > fit["z_knot"])),
                                   at_legacy_cap=int(sum(capped)), maximum=float(replayed.max())))
    return tuple(pd.DataFrame(records) for records in (rows, fits, caps, excursions))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("out_similarity"))
    parser.add_argument("--split-root", type=Path, default=Path("outputs_splits_similarity"))
    parser.add_argument("--locked-analysis", type=Path, default=Path("analysis/similarity_study"))
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/local_similarity/efflux_inverse"))
    args = parser.parse_args()
    curves, fits, caps, excursions = replay(args.run_root, args.split_root)
    original = pd.read_csv(args.locked_analysis / "per_seed_learning_curves.csv")
    retained = original.loc[original.endpoint != ENDPOINT]
    expected = original.loc[original.endpoint == ENDPOINT].set_index(KEYS).sort_index()
    observed = curves.set_index(KEYS).sort_index().original.rename("value")
    pd.testing.assert_series_equal(observed, expected.value, check_exact=False,
                                   rtol=1e-10, atol=1e-10)

    config = json.loads((args.locked_analysis / "analysis_config.json").read_text())
    revised_curves = pd.concat([retained, curves.drop(columns="original")], ignore_index=True)
    effects = paired_effects(summarize_per_seed(revised_curves))
    inference = infer_effects(effects, config["n_boot"], config["bootstrap_seed"])
    locked = pd.read_csv(args.locked_analysis / "paired_split_inference.csv")
    keys = ["split_mode", "backend", "endpoint", "compare_method", "metric", "summary", "comparison"]
    comparison = locked.merge(inference, on=keys, suffixes=("_original", "_replayed"),
                              validate="one_to_one")
    if len(comparison) != len(locked) or len(comparison) != len(inference):
        raise ValueError("Original and replayed inference families differ")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("fit_parameters", fits), ("capped_predictions", caps),
        ("round_excursions", excursions), ("efflux_round_metrics", curves),
        ("comparison", comparison),
    ):
        frame.to_csv(args.out_dir / f"{name}.csv", index=False)
    print(f"Verified and replayed {len(excursions)} rounds, {len(caps)} capped predictions; "
          f"recomputed {len(comparison)} paired tests in their original families.")


if __name__ == "__main__":
    main()

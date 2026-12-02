#!/usr/bin/env python3
"""Post-hoc uncertainty actionability diagnostics for the final ADMET runs.

This script intentionally does not retrain models or re-score unlabeled pools.
It reads only existing prediction, acquisition, split, and paired-analysis
artifacts to separate:

  * uncertainty quality: does uncertainty rank high-error test molecules?
  * acquisition behavior: what molecules did each acquisition method select?
  * acquisition usefulness: did that batch improve the next-round model?

Test-set diagnostics are post-hoc paper analysis only. Test data must not be
used for acquisition, calibration, tuning, model selection, or run filtering.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/admet_actionability_mpl")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHOD_DISPLAY_LABELS = {
    "random": "Random",
    "epistemic": "Epistemic Top-k",
    "noiseaware": "Noise-Aware",
    "covdrop": "COVDROP",
    "batchbald": "NN-Cov",
    "badge": "BADGE",
    "coreset": "Core-set",
}

DEFAULT_METHODS = (
    "random",
    "epistemic",
    "noiseaware",
    "covdrop",
    "batchbald",
    "badge",
    "coreset",
)
UNCERTAINTY_COLS = (
    "epistemic_var",
    "total_var",
    "mutual_info",
    "aleatoric_var",
)
PRED_USECOLS = {
    "labeled",
    "y_true",
    "y_pred",
    "abs_error",
    "sq_error",
    "covered",
    *UNCERTAINTY_COLS,
}
EPS = 1e-12


def parse_csv_list(value: str | None, cast=str) -> list:
    """Parse a comma-separated CLI value into a list with an optional caster."""

    if value is None:
        return []
    value = str(value).strip()
    if not value:
        return []
    return [cast(x.strip()) for x in value.split(",") if x.strip()]


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return it as a Path."""

    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def pred_file(
    root: str,
    split_mode: str,
    seed: int,
    endpoint: str,
    method: str,
    round_idx: int,
) -> Path:
    """Return the prediction CSV path for one backend/seed/endpoint/method/round."""

    return (
        Path(root)
        / "outputs_predictions"
        / split_mode
        / f"seed{seed}"
        / endpoint
        / method
        / f"round{round_idx}_test_predictions.csv"
    )


def acq_file(
    root: str,
    split_mode: str,
    seed: int,
    endpoint: str,
    method: str,
    round_idx: int,
) -> Path:
    """Return the selected-acquisition CSV path for one run key."""

    return (
        Path(root)
        / "outputs_acquisition"
        / split_mode
        / f"seed{seed}"
        / endpoint
        / method
        / f"round{round_idx}_selected.csv"
    )


def train_pool_file(split_root: str, split_mode: str, seed: int, endpoint: str) -> Path:
    """Return the immutable train-pool split artifact path for one endpoint."""

    return Path(split_root) / split_mode / f"seed{seed}" / endpoint / "train_pool.csv"


def discover_rounds(
    root: str,
    split_mode: str,
    seed: int,
    endpoint: str,
    method: str,
    max_round: int | None,
) -> list[int]:
    """Discover prediction rounds available for a backend run key."""

    pattern = (
        Path(root)
        / "outputs_predictions"
        / split_mode
        / f"seed{seed}"
        / endpoint
        / method
        / "round*_test_predictions.csv"
    )
    rounds = []
    for path in glob.glob(str(pattern)):
        m = re.search(r"round(\d+)_test_predictions\.csv$", path)
        if not m:
            continue
        r = int(m.group(1))
        if max_round is None or r <= max_round:
            rounds.append(r)
    return sorted(set(rounds))


def load_prediction(path: Path) -> pd.DataFrame | None:
    """Load the subset of prediction columns needed for diagnostics."""

    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, usecols=lambda c: c in PRED_USECOLS)
    except Exception:
        return None
    if "abs_error" not in df.columns and {"y_true", "y_pred"}.issubset(df.columns):
        df["abs_error"] = (pd.to_numeric(df["y_true"], errors="coerce") - pd.to_numeric(df["y_pred"], errors="coerce")).abs()
    if "sq_error" not in df.columns and "abs_error" in df.columns:
        df["sq_error"] = pd.to_numeric(df["abs_error"], errors="coerce") ** 2
    return df


def rmse_from_df(df: pd.DataFrame | None) -> float:
    """Compute RMSE from a prediction DataFrame, returning NaN if unavailable."""

    if df is None or df.empty:
        return float("nan")
    if "sq_error" in df.columns:
        vals = pd.to_numeric(df["sq_error"], errors="coerce")
    elif {"y_true", "y_pred"}.issubset(df.columns):
        vals = (
            pd.to_numeric(df["y_true"], errors="coerce")
            - pd.to_numeric(df["y_pred"], errors="coerce")
        ) ** 2
    else:
        return float("nan")
    vals = vals.replace([np.inf, -np.inf], np.nan).dropna()
    if vals.empty:
        return float("nan")
    return float(np.sqrt(vals.mean()))


def mae_from_df(df: pd.DataFrame | None) -> float:
    """Compute MAE from a prediction DataFrame, returning NaN if unavailable."""

    if df is None or df.empty:
        return float("nan")
    if "abs_error" in df.columns:
        vals = pd.to_numeric(df["abs_error"], errors="coerce")
    elif {"y_true", "y_pred"}.issubset(df.columns):
        vals = (
            pd.to_numeric(df["y_true"], errors="coerce")
            - pd.to_numeric(df["y_pred"], errors="coerce")
        ).abs()
    else:
        return float("nan")
    vals = vals.replace([np.inf, -np.inf], np.nan).dropna()
    if vals.empty:
        return float("nan")
    return float(vals.mean())


def picp_from_df(df: pd.DataFrame | None) -> float:
    """Compute empirical prediction-interval coverage from a prediction table."""

    if df is None or df.empty or "covered" not in df.columns:
        return float("nan")
    vals = pd.to_numeric(df["covered"], errors="coerce")
    vals = vals.replace([np.inf, -np.inf], np.nan).dropna()
    if vals.empty:
        return float("nan")
    return float(vals.mean())


def safe_spearman(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """Compute Spearman correlation after dropping invalid and constant inputs."""

    tmp = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(tmp) < 3:
        return float("nan"), float("nan")
    if tmp["x"].nunique() < 2 or tmp["y"].nunique() < 2:
        return float("nan"), float("nan")
    corr, pval = spearmanr(tmp["x"].to_numpy(), tmp["y"].to_numpy())
    return float(corr), float(pval)


def top_decile_stats(unc: pd.Series, err: pd.Series) -> dict[str, float]:
    """Summarize how much high-uncertainty molecules overlap high-error molecules."""

    tmp = pd.DataFrame({"unc": unc, "err": err}).replace([np.inf, -np.inf], np.nan).dropna()
    n = len(tmp)
    if n < 2:
        return {
            "top_decile_error_ratio": float("nan"),
            "top_decile_overlap_rate": float("nan"),
            "top_decile_mean_abs_error": float("nan"),
            "rest_mean_abs_error": float("nan"),
        }
    k = max(1, int(math.ceil(0.10 * n)))
    top_unc = set(tmp.sort_values("unc", ascending=False).head(k).index)
    top_err = set(tmp.sort_values("err", ascending=False).head(k).index)
    top_vals = tmp.loc[list(top_unc), "err"]
    rest_vals = tmp.loc[[idx for idx in tmp.index if idx not in top_unc], "err"]
    top_mean = float(top_vals.mean()) if len(top_vals) else float("nan")
    rest_mean = float(rest_vals.mean()) if len(rest_vals) else float("nan")
    ratio = top_mean / max(rest_mean, EPS) if np.isfinite(rest_mean) else float("nan")
    return {
        "top_decile_error_ratio": float(ratio),
        "top_decile_overlap_rate": float(len(top_unc & top_err) / max(k, 1)),
        "top_decile_mean_abs_error": top_mean,
        "rest_mean_abs_error": rest_mean,
    }


def rank_bins(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Assign rank-ordered values to approximately equal-size integer bins."""

    n = len(values)
    if n == 0:
        return np.array([], dtype=int)
    n_bins = max(1, min(int(n_bins), n))
    order = np.argsort(values, kind="mergesort")
    bins = np.empty(n, dtype=int)
    bins[order] = np.floor(np.arange(n) * n_bins / n).astype(int)
    bins = np.minimum(bins, n_bins - 1)
    return bins


def compute_uncertainty_quality(
    backends: list[tuple[str, str]],
    split_mode: str,
    endpoints: list[str],
    seeds: list[int],
    methods: list[str],
    max_round: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str, int, str, int], dict[str, float]]]:
    """Measure post-hoc uncertainty/error ranking quality on test predictions."""

    quality_rows: list[dict] = []
    binned_rows: list[dict] = []
    response_metrics: dict[tuple[str, str, int, str, int], dict[str, float]] = {}

    for backend, root in backends:
        for endpoint in endpoints:
            print(f"[actionability] uncertainty quality: {backend} / {endpoint}", flush=True)
            for seed in seeds:
                for method in methods:
                    rounds = discover_rounds(root, split_mode, seed, endpoint, method, max_round)
                    for round_idx in rounds:
                        df = load_prediction(pred_file(root, split_mode, seed, endpoint, method, round_idx))
                        if df is None or df.empty or "abs_error" not in df.columns:
                            continue
                        abs_error = pd.to_numeric(df["abs_error"], errors="coerce")
                        response_metrics[(backend, endpoint, seed, method, round_idx)] = {
                            "rmse": rmse_from_df(df),
                            "mae": mae_from_df(df),
                            "picp95": picp_from_df(df),
                            "labeled": float(pd.to_numeric(df.get("labeled", pd.Series([np.nan])), errors="coerce").dropna().iloc[0])
                            if "labeled" in df.columns and not pd.to_numeric(df["labeled"], errors="coerce").dropna().empty
                            else float("nan"),
                            "n_test": int(len(df)),
                        }
                        for unc_col in UNCERTAINTY_COLS:
                            if unc_col not in df.columns:
                                continue
                            unc = pd.to_numeric(df[unc_col], errors="coerce")
                            corr, pval = safe_spearman(unc, abs_error)
                            top_stats = top_decile_stats(unc, abs_error)
                            base = {
                                "backend": backend,
                                "endpoint": endpoint,
                                "seed": seed,
                                "method": method,
                                "round": round_idx,
                                "uncertainty_col": unc_col,
                                "n_test": int(len(df)),
                                "rmse": response_metrics[(backend, endpoint, seed, method, round_idx)]["rmse"],
                                "mae": response_metrics[(backend, endpoint, seed, method, round_idx)]["mae"],
                                "picp95": response_metrics[(backend, endpoint, seed, method, round_idx)]["picp95"],
                                "spearman_abs_error": corr,
                                "spearman_pvalue": pval,
                            }
                            base.update(top_stats)
                            quality_rows.append(base)

                            tmp = pd.DataFrame({"unc": unc, "abs_error": abs_error})
                            if "sq_error" in df.columns:
                                tmp["sq_error"] = pd.to_numeric(df["sq_error"], errors="coerce")
                            else:
                                tmp["sq_error"] = tmp["abs_error"] ** 2
                            if "covered" in df.columns:
                                tmp["covered"] = pd.to_numeric(df["covered"], errors="coerce")
                            tmp = tmp.replace([np.inf, -np.inf], np.nan).dropna(subset=["unc", "abs_error"])
                            if tmp.empty:
                                continue
                            n_bins = min(5, len(tmp))
                            if n_bins < 1:
                                continue
                            tmp["bin"] = rank_bins(tmp["unc"].to_numpy(dtype=float), n_bins)
                            for bin_idx, g in tmp.groupby("bin"):
                                row = {
                                    "backend": backend,
                                    "endpoint": endpoint,
                                    "seed": seed,
                                    "method": method,
                                    "round": round_idx,
                                    "uncertainty_col": unc_col,
                                    "bin": int(bin_idx),
                                    "n": int(len(g)),
                                    "mean_uncertainty": float(g["unc"].mean()),
                                    "mean_abs_error": float(g["abs_error"].mean()),
                                    "rmse": float(np.sqrt(g["sq_error"].mean())),
                                    "picp95": float(g["covered"].mean()) if "covered" in g.columns else float("nan"),
                                }
                                binned_rows.append(row)

    return pd.DataFrame(quality_rows), pd.DataFrame(binned_rows), response_metrics


def load_train_pool(split_root: str, split_mode: str, seed: int, endpoint: str) -> pd.DataFrame | None:
    """Load a train-pool split artifact with numeric columns normalized."""

    path = train_pool_file(split_root, split_mode, seed, endpoint)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "train_pool_idx" not in df.columns:
        return None
    df["train_pool_idx"] = pd.to_numeric(df["train_pool_idx"], errors="coerce").astype("Int64")
    df["cluster_id"] = pd.to_numeric(df.get("cluster_id", np.nan), errors="coerce")
    df["y_true"] = pd.to_numeric(df.get("y_true", np.nan), errors="coerce")
    return df


def robust_z(values: pd.Series, center: float, scale: float) -> pd.Series:
    """Return absolute robust z-scores using a supplied center and scale."""

    if not np.isfinite(scale) or scale <= 0:
        return pd.Series(np.nan, index=values.index)
    return (values - center).abs() / scale


def compute_batch_diagnostics(
    backends: list[tuple[str, str]],
    split_root: str,
    split_mode: str,
    endpoints: list[str],
    seeds: list[int],
    methods: list[str],
    max_round: int | None,
) -> pd.DataFrame:
    """Summarize diversity, tail selection, and uncertainty of acquired batches."""

    rows: list[dict] = []

    for backend, root in backends:
        for endpoint in endpoints:
            print(f"[actionability] batch diagnostics: {backend} / {endpoint}", flush=True)
            for seed in seeds:
                pool = load_train_pool(split_root, split_mode, seed, endpoint)
                if pool is None:
                    continue
                pool_idx_to_cluster = dict(zip(pool["train_pool_idx"].astype(int), pool["cluster_id"]))
                pool_y = pool["y_true"].dropna()
                q05 = float(pool_y.quantile(0.05)) if not pool_y.empty else float("nan")
                q95 = float(pool_y.quantile(0.95)) if not pool_y.empty else float("nan")
                y_median = float(pool_y.median()) if not pool_y.empty else float("nan")
                mad = float((pool_y - y_median).abs().median()) if not pool_y.empty else float("nan")
                robust_scale = 1.4826 * mad if np.isfinite(mad) and mad > 0 else float(pool_y.std(ddof=0))

                initial_pool_idx = set(
                    pool.loc[pd.to_numeric(pool.get("initial_labeled", 0), errors="coerce").fillna(0).astype(int) == 1, "train_pool_idx"]
                    .dropna()
                    .astype(int)
                    .tolist()
                )

                selected_by_method_round: dict[tuple[str, int], set[int]] = {}
                for method in methods:
                    rounds = []
                    pattern = (
                        Path(root)
                        / "outputs_acquisition"
                        / split_mode
                        / f"seed{seed}"
                        / endpoint
                        / method
                        / "round*_selected.csv"
                    )
                    for path in glob.glob(str(pattern)):
                        m = re.search(r"round(\d+)_selected\.csv$", path)
                        if not m:
                            continue
                        round_idx = int(m.group(1))
                        if round_idx <= 0:
                            continue
                        if max_round is None or round_idx <= max_round:
                            rounds.append(round_idx)
                    for round_idx in sorted(set(rounds)):
                        df = pd.read_csv(acq_file(root, split_mode, seed, endpoint, method, round_idx))
                        if "pool_idx" not in df.columns:
                            continue
                        idxs = set(pd.to_numeric(df["pool_idx"], errors="coerce").dropna().astype(int).tolist())
                        selected_by_method_round[(method, round_idx)] = idxs

                for method in methods:
                    method_rounds = sorted(r for (m, r) in selected_by_method_round if m == method)
                    for round_idx in method_rounds:
                        path = acq_file(root, split_mode, seed, endpoint, method, round_idx)
                        if not path.exists():
                            continue
                        acq = pd.read_csv(path)
                        if acq.empty or "pool_idx" not in acq.columns:
                            continue
                        acq["pool_idx"] = pd.to_numeric(acq["pool_idx"], errors="coerce").astype("Int64")
                        acq = acq.dropna(subset=["pool_idx"]).copy()
                        acq["pool_idx"] = acq["pool_idx"].astype(int)
                        prior_selected = set()
                        for prior_round in method_rounds:
                            if prior_round >= round_idx:
                                break
                            prior_selected |= selected_by_method_round.get((method, prior_round), set())
                        labeled_before = initial_pool_idx | prior_selected
                        labeled_clusters = {
                            pool_idx_to_cluster[i]
                            for i in labeled_before
                            if i in pool_idx_to_cluster and pd.notna(pool_idx_to_cluster[i])
                        }

                        merged = acq.merge(
                            pool[["train_pool_idx", "cluster_id", "y_true"]],
                            left_on="pool_idx",
                            right_on="train_pool_idx",
                            how="left",
                            suffixes=("", "_pool"),
                        )
                        labels = pd.to_numeric(
                            merged["true_label"] if "true_label" in merged.columns else merged["y_true"],
                            errors="coerce",
                        )
                        clusters = merged["cluster_id"].dropna()
                        batch_size = int(len(merged))
                        unique_clusters = int(clusters.nunique()) if batch_size else 0
                        cluster_counts = clusters.value_counts()
                        dominant_cluster_fraction = (
                            float(cluster_counts.iloc[0] / batch_size) if batch_size and len(cluster_counts) else float("nan")
                        )
                        new_cluster_count = int(
                            sum(1 for c in set(clusters.tolist()) if c not in labeled_clusters)
                        )
                        tail_mask = (labels < q05) | (labels > q95)
                        z = robust_z(labels, y_median, robust_scale)

                        epi = pd.to_numeric(merged.get("epistemic_var", np.nan), errors="coerce")
                        ale = pd.to_numeric(merged.get("aleatoric_var", np.nan), errors="coerce")
                        total = pd.to_numeric(merged.get("total_var", np.nan), errors="coerce")
                        mi = pd.to_numeric(merged.get("mutual_info", np.nan), errors="coerce")
                        ratio = epi / np.maximum(ale, EPS)
                        ale_frac = ale / np.maximum(total, EPS)

                        row = {
                            "backend": backend,
                            "endpoint": endpoint,
                            "seed": seed,
                            "method": method,
                            "round": round_idx,
                            "batch_size": batch_size,
                            "unique_selected_clusters": unique_clusters,
                            "cluster_coverage_ratio": float(unique_clusters / batch_size) if batch_size else float("nan"),
                            "dominant_cluster_fraction": dominant_cluster_fraction,
                            "redundancy_score": float(1.0 - unique_clusters / batch_size) if batch_size else float("nan"),
                            "new_cluster_fraction": float(new_cluster_count / max(unique_clusters, 1)) if unique_clusters else float("nan"),
                            "epistemic_var_mean": float(epi.mean()),
                            "epistemic_var_median": float(epi.median()),
                            "aleatoric_var_mean": float(ale.mean()),
                            "aleatoric_var_median": float(ale.median()),
                            "total_var_mean": float(total.mean()),
                            "total_var_median": float(total.median()),
                            "mutual_info_mean": float(mi.mean()),
                            "mutual_info_median": float(mi.median()),
                            "epistemic_to_aleatoric_mean": float(ratio.replace([np.inf, -np.inf], np.nan).mean()),
                            "aleatoric_fraction_mean": float(ale_frac.replace([np.inf, -np.inf], np.nan).mean()),
                            "tail_fraction": float(tail_mask.mean()) if len(tail_mask) else float("nan"),
                            "mean_abs_robust_z": float(z.mean()),
                            "join_missing_train_pool": int(merged["train_pool_idx"].isna().sum()),
                        }
                        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    random_cols = [
        "cluster_coverage_ratio",
        "dominant_cluster_fraction",
        "redundancy_score",
        "new_cluster_fraction",
        "epistemic_var_mean",
        "aleatoric_var_mean",
        "total_var_mean",
        "mutual_info_mean",
        "epistemic_to_aleatoric_mean",
        "aleatoric_fraction_mean",
        "tail_fraction",
        "mean_abs_robust_z",
    ]
    random_ref = out[out["method"] == "random"][
        ["backend", "endpoint", "seed", "round", *random_cols]
    ].rename(columns={c: f"{c}_random" for c in random_cols})
    out = out.merge(random_ref, on=["backend", "endpoint", "seed", "round"], how="left")
    for col in random_cols:
        out[f"{col}_minus_random"] = out[col] - out[f"{col}_random"]
    return out


def compute_next_round_response(
    response_metrics: dict[tuple[str, str, int, str, int], dict[str, float]],
    methods: list[str],
) -> pd.DataFrame:
    """Compute each acquisition round's next-round metric change versus random."""

    rows: list[dict] = []
    for key, after in response_metrics.items():
        backend, endpoint, seed, method, round_idx = key
        if round_idx <= 0:
            continue
        before = response_metrics.get((backend, endpoint, seed, method, round_idx - 1))
        if before is None:
            continue
        rows.append(
            {
                "backend": backend,
                "endpoint": endpoint,
                "seed": seed,
                "method": method,
                "round": round_idx,
                "rmse_before": before.get("rmse", float("nan")),
                "rmse_after": after.get("rmse", float("nan")),
                "next_delta_rmse": after.get("rmse", float("nan")) - before.get("rmse", float("nan")),
                "mae_before": before.get("mae", float("nan")),
                "mae_after": after.get("mae", float("nan")),
                "next_delta_mae": after.get("mae", float("nan")) - before.get("mae", float("nan")),
                "picp95_before": before.get("picp95", float("nan")),
                "picp95_after": after.get("picp95", float("nan")),
                "labeled_before": before.get("labeled", float("nan")),
                "labeled_after": after.get("labeled", float("nan")),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    random_ref = out[out["method"] == "random"][
        ["backend", "endpoint", "seed", "round", "next_delta_rmse", "next_delta_mae"]
    ].rename(
        columns={
            "next_delta_rmse": "next_delta_rmse_random",
            "next_delta_mae": "next_delta_mae_random",
        }
    )
    out = out.merge(random_ref, on=["backend", "endpoint", "seed", "round"], how="left")
    out["next_delta_rmse_vs_random"] = out["next_delta_rmse"] - out["next_delta_rmse_random"]
    out["next_delta_mae_vs_random"] = out["next_delta_mae"] - out["next_delta_mae_random"]
    return out


def load_final_usefulness(paired_dir: str, name_a: str, name_b: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load final-round RMSE deltas from paired bootstrap outputs."""

    within_frames = []
    for backend, fn in [
        (name_a, "within_mc_dropout_per_seed.csv"),
        (name_b, "within_deep_ensemble_per_seed.csv"),
    ]:
        path = Path(paired_dir) / fn
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df[(df["metric"] == "RMSE") & (df["round_label"] == "final")].copy()
        if df.empty:
            continue
        df["backend"] = backend
        keep = ["backend", "endpoint", "seed", "compare_method", "observed_delta"]
        df = df[keep].rename(
            columns={
                "compare_method": "method",
                "observed_delta": "final_delta_rmse_vs_random",
            }
        )
        within_frames.append(df)
    within = pd.concat(within_frames, ignore_index=True) if within_frames else pd.DataFrame()

    cross_path = Path(paired_dir) / "cross_backend_per_seed.csv"
    if cross_path.exists():
        cross = pd.read_csv(cross_path)
        cross = cross[(cross["metric"] == "RMSE") & (cross["round_label"] == "final")].copy()
        cross = cross[["endpoint", "method", "seed", "observed_delta"]].rename(
            columns={"observed_delta": "final_delta_rmse_deep_ensemble_minus_mc_dropout"}
        )
    else:
        cross = pd.DataFrame()
    return within, cross


def load_final_significance(paired_dir: str, name_a: str, name_b: str) -> pd.DataFrame:
    """Load final-round significant RMSE wins/losses for each backend."""

    frames = []
    for backend, fn in [
        (name_a, "within_mc_dropout_mean_bootstrap.csv"),
        (name_b, "within_deep_ensemble_mean_bootstrap.csv"),
    ]:
        path = Path(paired_dir) / fn
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df[(df["metric"] == "RMSE") & (df["round_label"] == "final")].copy()
        if df.empty:
            continue
        df["backend"] = backend
        adjusted = df["bh_significant"].fillna(False).astype(bool)
        delta = pd.to_numeric(df["mean_observed_delta"], errors="coerce")
        df["final_rmse_sig_win"] = adjusted & (delta < 0)
        df["final_rmse_sig_loss"] = adjusted & (delta > 0)
        frames.append(df[["backend", "endpoint", "compare_method", "final_rmse_sig_win", "final_rmse_sig_loss"]])
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).rename(columns={"compare_method": "method"})


def join_actionability(
    batch: pd.DataFrame,
    response: pd.DataFrame,
    quality: pd.DataFrame,
    final_within: pd.DataFrame,
    final_cross: pd.DataFrame,
) -> pd.DataFrame:
    """Join batch diagnostics, next-round response, uncertainty quality, and final deltas."""

    if batch.empty:
        return batch
    joined = batch.merge(response, on=["backend", "endpoint", "seed", "method", "round"], how="left")

    q = quality[quality["uncertainty_col"] == "epistemic_var"].copy()
    if not q.empty:
        q["round"] = q["round"] + 1
        q = q[
            [
                "backend",
                "endpoint",
                "seed",
                "method",
                "round",
                "spearman_abs_error",
                "top_decile_error_ratio",
                "top_decile_overlap_rate",
            ]
        ].rename(
            columns={
                "spearman_abs_error": "pre_acq_epistemic_abs_error_spearman",
                "top_decile_error_ratio": "pre_acq_top_decile_error_ratio",
                "top_decile_overlap_rate": "pre_acq_top_decile_overlap_rate",
            }
        )
        joined = joined.merge(q, on=["backend", "endpoint", "seed", "method", "round"], how="left")

    if not final_within.empty:
        joined = joined.merge(final_within, on=["backend", "endpoint", "seed", "method"], how="left")
    if not final_cross.empty:
        joined = joined.merge(final_cross, on=["endpoint", "seed", "method"], how="left")
    return joined


def label_actionability(row: pd.Series, global_uncertainty_median: float) -> str:
    """Assign a qualitative actionability label from aggregate diagnostics."""

    unc = row.get("median_epistemic_abs_error_spearman", np.nan)
    next_gain = row.get("median_next_delta_rmse_vs_random", np.nan)
    wins = row.get("final_rmse_sig_wins", 0)
    losses = row.get("final_rmse_sig_losses", 0)
    cov = row.get("median_cluster_coverage_ratio_minus_random", np.nan)
    red = row.get("median_redundancy_score_minus_random", np.nan)
    tail = row.get("median_tail_fraction_minus_random", np.nan)
    ale = row.get("median_aleatoric_fraction_mean_minus_random", np.nan)

    unc_good = np.isfinite(unc) and np.isfinite(global_uncertainty_median) and unc >= global_uncertainty_median
    benefit = (np.isfinite(next_gain) and next_gain < 0) or (wins > losses)
    diversity_limited = (np.isfinite(cov) and cov < -0.05) or (np.isfinite(red) and red > 0.05)
    noise_tail_limited = (np.isfinite(tail) and tail > 0.02) or (np.isfinite(ale) and ale > 0.05)

    if unc_good and benefit:
        return "actionable_uncertainty"
    if unc_good and not benefit:
        return "good_uncertainty_poor_acquisition"
    if diversity_limited:
        return "diversity_limited"
    if noise_tail_limited:
        return "noise_or_tail_limited"
    return "weak_or_mixed_signal"


def summarize_actionability(joined: pd.DataFrame, final_sig: pd.DataFrame) -> pd.DataFrame:
    """Aggregate joined diagnostics to endpoint/backend and endpoint summaries."""

    if joined.empty:
        return pd.DataFrame()
    nonrandom = joined[joined["method"] != "random"].copy()
    if nonrandom.empty:
        return pd.DataFrame()

    agg_map = {
        "pre_acq_epistemic_abs_error_spearman": "median",
        "pre_acq_top_decile_error_ratio": "median",
        "next_delta_rmse_vs_random": "median",
        "cluster_coverage_ratio_minus_random": "median",
        "redundancy_score_minus_random": "median",
        "tail_fraction_minus_random": "median",
        "aleatoric_fraction_mean_minus_random": "median",
        "final_delta_rmse_vs_random": "median",
    }
    summaries = []
    for group_cols in [["backend", "endpoint"], ["endpoint"]]:
        g = nonrandom.groupby(group_cols, dropna=False).agg(agg_map).reset_index()
        rename = {
            "pre_acq_epistemic_abs_error_spearman": "median_epistemic_abs_error_spearman",
            "pre_acq_top_decile_error_ratio": "median_top_decile_error_ratio",
            "next_delta_rmse_vs_random": "median_next_delta_rmse_vs_random",
            "cluster_coverage_ratio_minus_random": "median_cluster_coverage_ratio_minus_random",
            "redundancy_score_minus_random": "median_redundancy_score_minus_random",
            "tail_fraction_minus_random": "median_tail_fraction_minus_random",
            "aleatoric_fraction_mean_minus_random": "median_aleatoric_fraction_mean_minus_random",
            "final_delta_rmse_vs_random": "median_final_delta_rmse_vs_random",
        }
        g = g.rename(columns=rename)
        if "backend" not in g.columns:
            g.insert(0, "backend", "all_backends")
        summaries.append(g)
    summary = pd.concat(summaries, ignore_index=True)

    if not final_sig.empty:
        sig = final_sig[final_sig["method"] != "random"].groupby(["backend", "endpoint"]).agg(
            final_rmse_sig_wins=("final_rmse_sig_win", "sum"),
            final_rmse_sig_losses=("final_rmse_sig_loss", "sum"),
        ).reset_index()
        summary = summary.merge(sig, on=["backend", "endpoint"], how="left")
        sig_all = final_sig[final_sig["method"] != "random"].groupby(["endpoint"]).agg(
            final_rmse_sig_wins=("final_rmse_sig_win", "sum"),
            final_rmse_sig_losses=("final_rmse_sig_loss", "sum"),
        ).reset_index()
        sig_all.insert(0, "backend", "all_backends")
        summary = summary.merge(
            sig_all,
            on=["backend", "endpoint"],
            how="left",
            suffixes=("", "_all"),
        )
        for col in ["final_rmse_sig_wins", "final_rmse_sig_losses"]:
            all_col = f"{col}_all"
            if all_col in summary.columns:
                summary[col] = summary[col].combine_first(summary[all_col])
                summary = summary.drop(columns=[all_col])
    else:
        summary["final_rmse_sig_wins"] = np.nan
        summary["final_rmse_sig_losses"] = np.nan

    summary["final_rmse_sig_wins"] = summary["final_rmse_sig_wins"].fillna(0).astype(int)
    summary["final_rmse_sig_losses"] = summary["final_rmse_sig_losses"].fillna(0).astype(int)
    global_unc = float(summary["median_epistemic_abs_error_spearman"].median(skipna=True))
    summary["qualitative_label"] = summary.apply(label_actionability, axis=1, global_uncertainty_median=global_unc)
    return summary


def save_figures(out_dir: Path, joined: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Write the actionability diagnostic figure set."""

    fig_dir = ensure_dir(out_dir / "figures")
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})

    nonrandom = joined[joined.get("method", "") != "random"].copy() if not joined.empty else pd.DataFrame()
    if not nonrandom.empty:
        scatter = nonrandom.groupby(["backend", "endpoint", "method"], dropna=False).agg(
            pre_acq_epistemic_abs_error_spearman=("pre_acq_epistemic_abs_error_spearman", "median"),
            final_delta_rmse_vs_random=("final_delta_rmse_vs_random", "median"),
        ).reset_index()
    else:
        scatter = pd.DataFrame()
    fig, ax = plt.subplots(figsize=(7, 5))
    if not scatter.empty:
        for backend, g in scatter.groupby("backend"):
            ax.scatter(
                g["pre_acq_epistemic_abs_error_spearman"],
                g["final_delta_rmse_vs_random"],
                label=backend,
                alpha=0.75,
            )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Pre-acquisition uncertainty-error Spearman")
    ax.set_ylabel("Final Delta RMSE vs random")
    ax.set_title("Uncertainty quality vs acquisition benefit")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(fig_dir / "uncertainty_quality_vs_acquisition_gain.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    if not summary.empty:
        plot_sum = summary[summary["backend"] != "all_backends"]
        labels = sorted(plot_sum["qualitative_label"].dropna().unique())
        cmap = {lab: plt.cm.tab10(i % 10) for i, lab in enumerate(labels)}
        for lab, g in plot_sum.groupby("qualitative_label"):
            ax.scatter(
                g["median_epistemic_abs_error_spearman"],
                g["median_next_delta_rmse_vs_random"],
                label=lab,
                alpha=0.8,
                color=cmap.get(lab),
            )
        for _, row in plot_sum.iterrows():
            ax.annotate(str(row["endpoint"])[:10], (row["median_epistemic_abs_error_spearman"], row["median_next_delta_rmse_vs_random"]), fontsize=6, alpha=0.65)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Median uncertainty-error Spearman")
    ax.set_ylabel("Median next-round Delta RMSE vs random")
    ax.set_title("Endpoint actionability quadrants")
    ax.legend(loc="best", fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "endpoint_actionability_quadrants.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    if not nonrandom.empty:
        div = nonrandom.groupby(["backend", "endpoint", "method"], dropna=False).agg(
            cluster_coverage_ratio_minus_random=("cluster_coverage_ratio_minus_random", "median"),
            next_delta_rmse_vs_random=("next_delta_rmse_vs_random", "median"),
        ).reset_index()
        for backend, g in div.groupby("backend"):
            ax.scatter(
                g["cluster_coverage_ratio_minus_random"],
                g["next_delta_rmse_vs_random"],
                label=backend,
                alpha=0.75,
                s=42,
            )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Cluster coverage ratio minus random")
    ax.set_ylabel("Next-round Delta RMSE vs random")
    ax.set_title("Batch diversity vs next-round response")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(fig_dir / "batch_diversity_vs_next_gain.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    if not nonrandom.empty:
        heat_cols = [
            "next_delta_rmse_vs_random",
            "cluster_coverage_ratio_minus_random",
            "tail_fraction_minus_random",
            "aleatoric_fraction_mean_minus_random",
            "final_delta_rmse_vs_random",
        ]
        heat = nonrandom.groupby("method")[heat_cols].median().reindex([m for m in DEFAULT_METHODS if m != "random"])
        vals = heat.to_numpy(dtype=float)
        im = ax.imshow(vals, aspect="auto", cmap="coolwarm", vmin=np.nanpercentile(vals, 5), vmax=np.nanpercentile(vals, 95))
        ax.set_xticks(range(len(heat_cols)))
        ax.set_xticklabels(
            ["next RMSE", "cluster cov.", "tail frac.", "ale frac.", "final RMSE"],
            rotation=35,
            ha="right",
        )
        ax.set_yticks(range(len(heat.index)))
        ax.set_yticklabels([METHOD_DISPLAY_LABELS.get(m, m) for m in heat.index])
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                if np.isfinite(vals[i, j]):
                    ax.text(j, i, f"{vals[i, j]:.2g}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.85)
    ax.set_title("Median method diagnostics")
    fig.tight_layout()
    fig.savefig(fig_dir / "method_diagnostic_heatmap.png", dpi=180)
    plt.close(fig)


def write_report(out_dir: Path, summary: pd.DataFrame, joined: pd.DataFrame) -> None:
    """Write a concise Markdown report from actionability diagnostics."""

    lines = [
        "# Uncertainty Actionability Diagnostics",
        "",
        "This is a post-hoc diagnostic analysis over existing final artifacts. Test-set",
        "predictions are used only for paper analysis; test data was not used for",
        "acquisition, calibration, tuning, model selection, or run filtering.",
        "",
        "Full-pool uncertainty for unselected molecules was not saved, so selected-vs-pool",
        "uncertainty comparisons are not possible from the current artifacts. Random",
        "selected batches are used as the empirical coverage/diversity baseline.",
        "",
    ]
    if summary.empty:
        lines.append("No summary rows were produced.")
    else:
        label_counts = summary["qualitative_label"].value_counts().to_dict()
        lines.extend(
            [
                "## Qualitative Label Counts",
                "",
                *[f"- `{k}`: {v}" for k, v in label_counts.items()],
                "",
                "## Endpoint Summary",
                "",
                "| Backend | Endpoint | Label | Median uncertainty-error rho | Median next Delta RMSE vs random | RMSE wins/losses |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        display = summary.sort_values(["backend", "endpoint"])
        for _, row in display.iterrows():
            lines.append(
                f"| {row['backend']} | {row['endpoint']} | `{row['qualitative_label']}` | "
                f"{row['median_epistemic_abs_error_spearman']:.3f} | "
                f"{row['median_next_delta_rmse_vs_random']:.3f} | "
                f"{int(row['final_rmse_sig_wins'])}/{int(row['final_rmse_sig_losses'])} |"
            )
    if not joined.empty:
        nonrandom = joined[joined["method"] != "random"]
        med_next = float(nonrandom["next_delta_rmse_vs_random"].median(skipna=True))
        med_cov = float(nonrandom["cluster_coverage_ratio_minus_random"].median(skipna=True))
        med_tail = float(nonrandom["tail_fraction_minus_random"].median(skipna=True))
        lines.extend(
            [
                "",
                "## Aggregate Diagnostics",
                "",
                f"- Median next-round Delta RMSE vs random: `{med_next:.4g}`.",
                f"- Median cluster coverage ratio minus random: `{med_cov:.4g}`.",
                f"- Median tail fraction minus random: `{med_tail:.4g}`.",
                "",
                "Negative next-round Delta RMSE vs random means a method improved more than",
                "random over the same backend, endpoint, seed, and round.",
            ]
        )
    (out_dir / "actionability_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    """Run all actionability diagnostic phases and write CSV, figure, and report outputs."""

    out_dir = ensure_dir(args.out_dir)
    endpoints = parse_csv_list(args.endpoints)
    seeds = parse_csv_list(args.seeds, int)
    methods = parse_csv_list(args.methods) or list(DEFAULT_METHODS)
    backends = [(args.name_a, args.root_a), (args.name_b, args.root_b)]

    print("[actionability] phase 1/6: uncertainty quality", flush=True)
    quality, binned, response_metrics = compute_uncertainty_quality(
        backends, args.split_mode, endpoints, seeds, methods, args.max_round
    )
    quality.to_csv(out_dir / "uncertainty_quality_by_round.csv", index=False)
    binned.to_csv(out_dir / "uncertainty_quality_binned.csv", index=False)

    print("[actionability] phase 2/6: batch diagnostics", flush=True)
    batch = compute_batch_diagnostics(
        backends, args.split_root, args.split_mode, endpoints, seeds, methods, args.max_round
    )
    batch.to_csv(out_dir / "batch_diagnostics.csv", index=False)

    print("[actionability] phase 3/6: next-round response", flush=True)
    response = compute_next_round_response(response_metrics, methods)
    response.to_csv(out_dir / "next_round_response.csv", index=False)

    print("[actionability] phase 4/6: joins and summaries", flush=True)
    final_within, final_cross = load_final_usefulness(args.paired_dir, args.name_a, args.name_b)
    final_sig = load_final_significance(args.paired_dir, args.name_a, args.name_b)
    joined = join_actionability(batch, response, quality, final_within, final_cross)
    joined.to_csv(out_dir / "actionability_joined.csv", index=False)

    summary = summarize_actionability(joined, final_sig)
    summary.to_csv(out_dir / "endpoint_actionability_summary.csv", index=False)

    print("[actionability] phase 5/6: figures", flush=True)
    save_figures(out_dir, joined, summary)
    print("[actionability] phase 6/6: report", flush=True)
    write_report(out_dir, summary, joined)

    print(f"[actionability] wrote outputs to {out_dir}")
    print(f"[actionability] uncertainty rows: {len(quality)}")
    print(f"[actionability] batch rows: {len(batch)}")
    print(f"[actionability] response rows: {len(response)}")
    print(f"[actionability] joined rows: {len(joined)}")
    print(f"[actionability] summary rows: {len(summary)}")


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for actionability diagnostics."""

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root_a", required=True)
    p.add_argument("--root_b", required=True)
    p.add_argument("--name_a", required=True)
    p.add_argument("--name_b", required=True)
    p.add_argument("--split_root", required=True)
    p.add_argument("--split_mode", default="cluster")
    p.add_argument("--endpoints", required=True)
    p.add_argument("--seeds", required=True)
    p.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    p.add_argument("--max_round", type=int, default=None)
    p.add_argument("--paired_dir", default="analysis/final_healthy/paired_analysis")
    p.add_argument("--out_dir", required=True)
    return p


def main() -> None:
    """CLI entrypoint for actionability diagnostics."""

    run(build_parser().parse_args())


if __name__ == "__main__":
    main()

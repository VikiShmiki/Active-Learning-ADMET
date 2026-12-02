#!/usr/bin/env python3
"""Generate supplementary tables and figures from paper-ready artifacts.

This script intentionally rebuilds learning-curve summaries from raw
per-round prediction CSVs instead of reusing copied outputs_summary files.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from final_protocol import (
    DEFAULT_ACQ_SIZE,
    DEFAULT_MAX_ROUNDS,
    DEFAULT_MC_PASSES_ACQ,
    DEFAULT_MC_PASSES_EVAL,
    DEFAULT_SEEDS,
    DEEP_ENSEMBLE_SIZE,
    ENDPOINT_SPECS,
    MAIN_ACQ_METHODS,
    MAX_CONFORMAL_BINS,
    MIN_CONFORMAL_BIN_SIZE,
    SHORTLIST_MULTIPLIER,
    DEFAULT_TARGET_COVERAGE,
)


PAPER_ENDPOINTS = [
    "LogD",
    "KSOL",
    "HLM CLint",
    "MLM CLint",
    "Caco-2 Papp A->B",
    "Caco-2 Permeability Efflux",
    "MPPB",
    "MBPB",
]

BACKENDS = [
    ("mc_dropout", "MC Dropout", "out_mc_dropout_paper_ready"),
    ("deep_ensemble", "Deep Ensemble", "out_ensemble_paper_ready"),
]
BACKEND_LABELS = {key: label for key, label, _ in BACKENDS}

METHODS = list(MAIN_ACQ_METHODS)
NON_RANDOM_METHODS = [m for m in METHODS if m != "random"]
METRICS = ["RMSE", "MAE", "PICP95", "AvgIntWidth", "NLL", "ACE95"]
PLOT_METRICS = ["RMSE", "MAE", "PICP95", "ACE95", "AvgIntWidth"]

UNITS = {
    "LogD": "---",
    "KSOL": "uM",
    "HLM CLint": "mL/min/kg",
    "MLM CLint": "mL/min/kg",
    "Caco-2 Papp A->B": "10^-6 cm/s",
    "Caco-2 Permeability Efflux": "---",
    "MPPB": "% unbound",
    "MBPB": "% unbound",
    "MGMB": "% unbound",
}

METHOD_LABELS = {
    "random": "Random",
    "epistemic": "Epistemic Top-k",
    "noiseaware": "Noise-Aware",
    "covdrop": "COVDROP",
    "batchbald": "NN-Cov",
    "badge": "BADGE",
    "coreset": "Core-set",
}

METHOD_COLORS = {
    "random": "#4D4D4D",
    "epistemic": "#0072B2",
    "noiseaware": "#009E73",
    "covdrop": "#D55E00",
    "batchbald": "#CC79A7",
    "badge": "#E69F00",
    "coreset": "#56B4E9",
}


def display_backend(value: object) -> str:
    """Return the manuscript-facing backend label for a stored backend key."""

    return BACKEND_LABELS.get(str(value), str(value))


def display_kind(value: object) -> str:
    """Format artifact kind names for supplementary tables."""

    return str(value).replace("_", " ")


def display_transform(value: object) -> str:
    """Shorten target-transform names for reader-facing protocol tables."""

    text = str(value)
    text = text.replace("_or_identity_fallback", "")
    text = text.replace("_bounded_0_100", "")
    return text


def tex_escape(value: object) -> str:
    """Escape a Python value for safe use in generated LaTeX table cells."""

    text = "" if value is None else str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def fmt_float(value: object, digits: int = 3, signed: bool = False) -> str:
    """Format finite numeric values for compact supplementary tables."""

    try:
        val = float(value)
    except (TypeError, ValueError):
        return tex_escape(value)
    if not math.isfinite(val):
        return "--"
    if abs(val) >= 10000:
        out = f"{val:.2e}"
    elif abs(val) >= 1000:
        out = f"{val:.1f}"
    else:
        out = f"{val:.{digits}f}"
    if signed and val > 0:
        out = "+" + out
    return out


def list_join(values: Iterable[object]) -> str:
    """Join iterable values into a comma-separated display string."""

    return ", ".join(str(v) for v in values)


def ensure_dirs(out_dir: Path) -> dict[str, Path]:
    """Create the supplementary output directory tree and return its paths."""

    dirs = {
        "root": out_dir,
        "figures": out_dir / "figures",
        "tables": out_dir / "tables",
        "tex": out_dir / "tex",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def parse_prediction_path(root: Path, path: Path) -> dict[str, object] | None:
    """Extract split, seed, endpoint, method, and round from a prediction path."""

    rel = path.relative_to(root).as_posix()
    pattern = (
        r"outputs_predictions/(?P<split_mode>[^/]+)/seed(?P<seed>\d+)/"
        r"(?P<endpoint>[^/]+)/(?P<method>[^/]+)/"
        r"round(?P<round>\d+)_test_predictions\.csv$"
    )
    match = re.search(pattern, rel)
    if match is None:
        return None
    out = match.groupdict()
    out["seed"] = int(out["seed"])
    out["round"] = int(out["round"])
    return out


def prediction_metrics_for_file(path: Path) -> dict[str, float | int]:
    """Compute learning-curve metrics from one prediction CSV."""

    cols = [
        "y_true",
        "y_true_t",
        "pred_mean_t",
        "y_pred",
        "lower",
        "upper",
        "covered",
        "labeled",
        "total_var",
    ]
    df = pd.read_csv(path, usecols=lambda col: col in cols)
    y_true = df["y_true"].to_numpy(dtype=np.float64)
    y_pred = df["y_pred"].to_numpy(dtype=np.float64)
    lower = df["lower"].to_numpy(dtype=np.float64)
    upper = df["upper"].to_numpy(dtype=np.float64)
    covered = df["covered"].to_numpy(dtype=np.float64)
    sq_error = (y_true - y_pred) ** 2
    abs_error = np.abs(y_true - y_pred)
    width = upper - lower

    pred_var = np.maximum(df["total_var"].to_numpy(dtype=np.float64), 1e-12)
    pred_var = np.nan_to_num(pred_var, nan=1e-12, posinf=1e12, neginf=1e-12)
    y_true_t = df["y_true_t"].to_numpy(dtype=np.float64)
    pred_mean_t = df["pred_mean_t"].to_numpy(dtype=np.float64)
    nll = 0.5 * (
        np.log(2 * math.pi * pred_var)
        + (y_true_t - pred_mean_t) ** 2 / (pred_var + 1e-12)
    )
    picp = float(np.nanmean(covered))
    return {
        "n_test": int(len(df)),
        "labeled": int(round(float(df["labeled"].iloc[0]))),
        "RMSE": float(np.sqrt(np.nanmean(sq_error))),
        "MAE": float(np.nanmean(abs_error)),
        "PICP95": picp,
        "AvgIntWidth": float(np.nanmean(width)),
        "NLL": float(np.nanmean(nll)),
        "ACE95": float(abs(picp - DEFAULT_TARGET_COVERAGE)),
    }


def build_learning_curve_data(roots: dict[str, Path]) -> pd.DataFrame:
    """Collect per-round learning-curve metrics from backend prediction roots."""

    rows: list[dict[str, object]] = []
    for backend, _, _ in BACKENDS:
        root = roots[backend]
        for path in sorted(root.rglob("*_test_predictions.csv")):
            parsed = parse_prediction_path(root, path)
            if parsed is None or parsed["endpoint"] not in PAPER_ENDPOINTS:
                continue
            row = {"backend": backend, **parsed, "path": path.as_posix()}
            row.update(prediction_metrics_for_file(path))
            rows.append(row)
    if not rows:
        raise RuntimeError("No paper-ready prediction files found.")
    df = pd.DataFrame(rows)
    order = {
        "endpoint": {v: i for i, v in enumerate(PAPER_ENDPOINTS)},
        "method": {v: i for i, v in enumerate(METHODS)},
        "backend": {v: i for i, (v, _, _) in enumerate(BACKENDS)},
    }
    return df.sort_values(
        by=["backend", "endpoint", "method", "seed", "round"],
        key=lambda s: s.map(order.get(s.name, {})).fillna(s),
    ).reset_index(drop=True)


def summarize_learning_curves(curves: pd.DataFrame) -> pd.DataFrame:
    """Aggregate learning-curve metrics by backend, endpoint, method, and round."""

    agg_cols = {}
    for metric in METRICS:
        agg_cols[f"{metric}_mean"] = (metric, "mean")
        agg_cols[f"{metric}_std"] = (metric, "std")
        agg_cols[f"{metric}_min"] = (metric, "min")
        agg_cols[f"{metric}_max"] = (metric, "max")
    agg_cols["labeled_mean"] = ("labeled", "mean")
    agg_cols["labeled_min"] = ("labeled", "min")
    agg_cols["labeled_max"] = ("labeled", "max")
    agg_cols["n_seeds"] = ("seed", "nunique")
    summary = (
        curves.groupby(["backend", "endpoint", "method", "round"], as_index=False)
        .agg(**agg_cols)
        .sort_values(["backend", "endpoint", "method", "round"])
    )
    return summary


def plot_learning_curves(summary: pd.DataFrame, fig_dir: Path) -> list[Path]:
    """Generate split-page learning-curve figures for the supplementary PDF."""

    paths: list[Path] = []
    backend_labels = {key: label for key, label, _ in BACKENDS}
    endpoint_groups = [
        ("part1", PAPER_ENDPOINTS[:4]),
        ("part2", PAPER_ENDPOINTS[4:]),
    ]
    for metric in PLOT_METRICS:
        for group_name, endpoints in endpoint_groups:
            fig, axes = plt.subplots(
                nrows=len(endpoints),
                ncols=len(BACKENDS),
                figsize=(13, 11),
                sharex=False,
                constrained_layout=True,
            )
            for r, endpoint in enumerate(endpoints):
                for c, (backend, _, _) in enumerate(BACKENDS):
                    ax = axes[r, c]
                    sub = summary[
                        (summary["endpoint"] == endpoint)
                        & (summary["backend"] == backend)
                    ]
                    for method in METHODS:
                        msub = sub[sub["method"] == method].sort_values("round")
                        if msub.empty:
                            continue
                        x = msub["labeled_mean"].to_numpy(dtype=float)
                        y = msub[f"{metric}_mean"].to_numpy(dtype=float)
                        ystd = (
                            msub[f"{metric}_std"]
                            .fillna(0.0)
                            .to_numpy(dtype=float)
                        )
                        label = METHOD_LABELS.get(method, method)
                        color = METHOD_COLORS.get(method)
                        ax.plot(x, y, label=label, color=color, linewidth=1.25)
                        if method != "random":
                            ax.fill_between(
                                x,
                                y - ystd,
                                y + ystd,
                                color=color,
                                alpha=0.08,
                                linewidth=0,
                            )
                    if metric == "PICP95":
                        ax.axhline(
                            DEFAULT_TARGET_COVERAGE,
                            color="black",
                            linestyle="--",
                            linewidth=0.8,
                            alpha=0.7,
                        )
                    if endpoint == "MBPB":
                        ax.text(
                            0.02,
                            0.92,
                            "round 10: n=7 seeds",
                            transform=ax.transAxes,
                            fontsize=7,
                            color="#444444",
                        )
                    ax.set_title(
                        f"{endpoint} - {backend_labels[backend]}",
                        fontsize=9,
                    )
                    ax.grid(alpha=0.25, linewidth=0.5)
                    if r == len(endpoints) - 1:
                        ax.set_xlabel("Labeled molecules")
                    if c == 0:
                        ax.set_ylabel(metric)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                ncol=7,
                fontsize=8,
                bbox_to_anchor=(0.5, 1.02),
            )
            out_path = fig_dir / f"learning_curves_{metric}_{group_name}.png"
            fig.savefig(out_path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            paths.append(out_path)
    return paths


def read_split_sizes(split_root: Path) -> pd.DataFrame:
    """Read split sizes for every locked endpoint and seed."""

    rows: list[dict[str, object]] = []
    for meta_path in sorted(split_root.glob("cluster/seed*/**/split_meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        endpoint = str(meta.get("endpoint", meta_path.parent.name))
        seed_text = meta_path.parent.parent.name.replace("seed", "")
        seed = int(seed_text)
        base = meta_path.parent
        row = {
            "endpoint": endpoint,
            "seed": seed,
            "included": "yes" if endpoint in PAPER_ENDPOINTS else "no",
            "train_pool_size": int(meta.get("train_pool_size") or len(pd.read_csv(base / "train_pool.csv"))),
            "validation_size": int(meta.get("validation_size") or len(pd.read_csv(base / "validation.csv"))),
            "test_size": int(meta.get("test_size") or len(pd.read_csv(base / "test.csv"))),
            "initial_labeled_size": int(
                meta.get("initial_labeled_size")
                or len(pd.read_csv(base / "initial_labeled.csv"))
            ),
            "cluster_count": int(meta.get("cluster_count", -1)),
            "target_transform": meta.get("target_transform", ""),
            "calibration": meta.get("calibration", ""),
        }
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["included", "endpoint", "seed"]).reset_index(drop=True)


def expected_key_rows(kind: str) -> pd.DataFrame:
    """Build the expected output-key grid for one artifact kind."""

    rounds = range(0, DEFAULT_MAX_ROUNDS + 1) if kind != "selected_acquisition" else range(1, DEFAULT_MAX_ROUNDS + 1)
    rows = []
    for backend, _, _ in BACKENDS:
        for endpoint in PAPER_ENDPOINTS:
            for seed in DEFAULT_SEEDS:
                for method in METHODS:
                    for round_idx in rounds:
                        rows.append(
                            {
                                "backend": backend,
                                "endpoint": endpoint,
                                "seed": seed,
                                "method": method,
                                "round": round_idx,
                                "kind": kind,
                            }
                        )
    return pd.DataFrame(rows)


def observed_keys(root: Path, backend: str, kind: str) -> pd.DataFrame:
    """List observed output keys in a backend root for one artifact kind."""

    if kind == "prediction":
        files = root.rglob("*_test_predictions.csv")
        pattern = r"outputs_predictions/cluster/seed(\d+)/([^/]+)/([^/]+)/round(\d+)_test_predictions\.csv$"
    elif kind == "selected_acquisition":
        files = root.rglob("round*_selected.csv")
        pattern = r"outputs_acquisition/cluster/seed(\d+)/([^/]+)/([^/]+)/round(\d+)_selected\.csv$"
    elif kind == "metadata":
        files = root.rglob("*_run_meta.json")
        pattern = r"metadata/cluster/seed(\d+)/([^/]+)/([^/]+)/round(\d+)_run_meta\.json$"
    else:
        raise ValueError(kind)
    rows = []
    for path in sorted(files):
        rel = path.relative_to(root).as_posix()
        match = re.search(pattern, rel)
        if not match:
            continue
        seed, endpoint, method, round_idx = match.groups()
        if endpoint not in PAPER_ENDPOINTS:
            continue
        rows.append(
            {
                "backend": backend,
                "endpoint": endpoint,
                "seed": int(seed),
                "method": method,
                "round": int(round_idx),
                "kind": kind,
            }
        )
    return pd.DataFrame(rows)


def build_completeness_tables(roots: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare expected and observed backend artifacts for paper endpoints."""

    observed_parts = []
    missing_parts = []
    for kind in ["prediction", "selected_acquisition", "metadata"]:
        expected = expected_key_rows(kind)
        observed = pd.concat(
            [observed_keys(roots[backend], backend, kind) for backend, _, _ in BACKENDS],
            ignore_index=True,
        )
        observed_parts.append(observed)
        merged = expected.merge(
            observed,
            on=["backend", "endpoint", "seed", "method", "round", "kind"],
            how="left",
            indicator=True,
        )
        missing = merged[merged["_merge"] == "left_only"].drop(columns=["_merge"])
        missing_parts.append(missing)

    observed_all = pd.concat(observed_parts, ignore_index=True)
    missing_all = pd.concat(missing_parts, ignore_index=True)
    initial_counts = []
    for backend, _, _ in BACKENDS:
        n_initial = len(
            [
                p
                for p in roots[backend].rglob("round0_initial_labeled.csv")
                if any(f"/{endpoint}/" in p.as_posix() for endpoint in PAPER_ENDPOINTS)
            ]
        )
        initial_counts.append(
            {
                "backend": backend,
                "kind": "initial_acquisition",
                "observed": n_initial,
                "expected": len(PAPER_ENDPOINTS) * len(DEFAULT_SEEDS) * len(METHODS),
            }
        )

    audit_rows = []
    for (backend, kind), sub in observed_all.groupby(["backend", "kind"]):
        expected_n = len(expected_key_rows(kind).query("backend == @backend"))
        audit_rows.append(
            {
                "backend": backend,
                "kind": kind,
                "observed": int(len(sub)),
                "expected": int(expected_n),
                "missing": int(expected_n - len(sub)),
            }
        )
    for row in initial_counts:
        row["missing"] = int(row["expected"] - row["observed"])
        audit_rows.append(row)
    audit = pd.DataFrame(audit_rows).sort_values(["backend", "kind"])

    if missing_all.empty:
        missing_summary = pd.DataFrame(
            columns=["backend", "kind", "endpoint", "round", "seeds", "methods", "n_missing"]
        )
    else:
        rows = []
        for keys, sub in missing_all.groupby(["backend", "kind", "endpoint", "round"]):
            backend, kind, endpoint, round_idx = keys
            methods = sorted(sub["method"].unique(), key=METHODS.index)
            seeds = sorted(sub["seed"].unique())
            method_text = "all 7 methods" if methods == METHODS else list_join(methods)
            rows.append(
                {
                    "backend": backend,
                    "kind": kind,
                    "endpoint": endpoint,
                    "round": int(round_idx),
                    "seeds": list_join(seeds),
                    "methods": method_text,
                    "n_missing": int(len(sub)),
                }
            )
        missing_summary = pd.DataFrame(rows).sort_values(["backend", "kind", "endpoint", "round"])
    return audit, missing_all, missing_summary


def significance_label(row: pd.Series) -> str:
    """Classify an FDR-adjusted paired comparison by effect direction."""

    if not bool(row["bh_significant"]):
        return "not significant"
    delta = float(row["mean_observed_delta"])
    better_if_negative = bool(row["better_if_negative_delta"])
    if (delta < 0 and better_if_negative) or (delta > 0 and not better_if_negative):
        return "improves"
    return "worsens"


def build_significance_summaries(paired_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize BH-adjusted paired wins and losses."""

    within_frames = []
    for path in [
        paired_dir / "within_mc_dropout_mean_bootstrap.csv",
        paired_dir / "within_deep_ensemble_mean_bootstrap.csv",
    ]:
        df = pd.read_csv(path)
        df["significance"] = df.apply(significance_label, axis=1)
        within_frames.append(df)
    within = pd.concat(within_frames, ignore_index=True)
    within_summary = (
        within.groupby(["backend", "compare_method", "metric", "significance"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
        .rename(columns={"compare_method": "method"})
    )
    for col in ["improves", "worsens", "not significant"]:
        if col not in within_summary.columns:
            within_summary[col] = 0
    within_summary = within_summary[
        ["backend", "method", "metric", "improves", "worsens", "not significant"]
    ]

    cross = pd.read_csv(paired_dir / "cross_backend_mean_bootstrap.csv")
    cross["significance"] = cross.apply(significance_label, axis=1)
    cross_summary = (
        cross.groupby(["method", "metric", "significance"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col in ["improves", "worsens", "not significant"]:
        if col not in cross_summary.columns:
            cross_summary[col] = 0
    cross_summary = cross_summary[["method", "metric", "improves", "worsens", "not significant"]]
    return within_summary, cross_summary


def build_actionability_method_summary(actionability_dir: Path) -> pd.DataFrame:
    """Load endpoint-level actionability diagnostics for supplementary tables."""

    joined = pd.read_csv(actionability_dir / "actionability_joined.csv")
    joined = joined[joined["method"].isin(NON_RANDOM_METHODS)].copy()
    fields = [
        "pre_acq_epistemic_abs_error_spearman",
        "pre_acq_top_decile_error_ratio",
        "next_delta_rmse_vs_random",
        "final_delta_rmse_vs_random",
        "cluster_coverage_ratio_minus_random",
        "tail_fraction_minus_random",
        "aleatoric_fraction_mean_minus_random",
    ]
    summary = (
        joined.groupby(["backend", "endpoint", "method"], as_index=False)
        .agg(
            n_cells=("round", "size"),
            **{f"median_{field}": (field, "median") for field in fields},
        )
        .sort_values(["backend", "endpoint", "method"])
    )
    return summary


def build_compute_method_summary(compute_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and normalize compute summaries for supplementary reporting."""

    frames = []
    for backend in ["mc_dropout", "deep_ensemble"]:
        frames.append(pd.read_csv(compute_dir / f"compute_agg_{backend}.csv"))
    full = pd.concat(frames, ignore_index=True)
    method = (
        full.groupby(["backend", "method"], as_index=False)
        .agg(
            endpoints=("endpoint", "nunique"),
            rounds_total=("n_rounds_total", "sum"),
            trained_models=("total_trained_models", "sum"),
            eval_passes=("total_inference_passes_eval", "sum"),
            acq_passes=("total_inference_passes_acq", "sum"),
            wall_time_sec=("total_wall_time_sec", "sum"),
            mean_round_wall_time_sec=("mean_round_wall_time_sec", "mean"),
        )
        .sort_values(["backend", "method"])
    )
    method["wall_time_hours"] = method["wall_time_sec"] / 3600.0
    full["wall_time_hours"] = full["total_wall_time_sec"] / 3600.0
    return method, full


def write_csv_tables(dirs: dict[str, Path], tables: dict[str, pd.DataFrame]) -> None:
    """Write all named DataFrames as supplementary CSV tables."""

    for name, df in tables.items():
        df.to_csv(dirs["tables"] / f"{name}.csv", index=False)


def table_rows(rows: list[list[object]]) -> list[str]:
    """Render a list of values as escaped LaTeX table rows."""

    return [" & ".join(tex_escape(cell) for cell in row) + r" \\" for row in rows]


def write_simple_table(
    path: Path,
    caption: str,
    label: str,
    headers: list[str],
    rows: list[list[object]],
    colspec: str,
    fontsize: str = r"\scriptsize",
) -> None:
    """Write a compact non-longtable LaTeX table snippet."""

    if not colspec.startswith("@{}"):
        colspec = f"@{{}}{colspec}@{{}}"
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        fontsize,
        r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        f"\\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        " & ".join(tex_escape(h) for h in headers) + r" \\",
        r"\midrule",
        *table_rows(rows),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_longtable(
    path: Path,
    caption: str,
    label: str,
    headers: list[str],
    rows: list[list[object]],
    colspec: str,
    landscape: bool = False,
    fontsize: str = r"\scriptsize",
) -> None:
    """Write a wrapped longtable snippet for large supplementary tables."""

    if not colspec.startswith("@{}"):
        colspec = f"@{{}}{colspec}@{{}}"
    lines = []
    if landscape:
        lines.append(r"\begin{landscape}")
    lines.extend(
        [
            "{",
            fontsize,
            r"\setlength{\tabcolsep}{2pt}",
            r"\renewcommand{\arraystretch}{1.08}",
            f"\\begin{{longtable}}{{{colspec}}}",
            f"\\caption{{{caption}}}\\label{{{label}}}\\\\",
            r"\toprule",
            " & ".join(tex_escape(h) for h in headers) + r" \\",
            r"\midrule",
            r"\endfirsthead",
            f"\\caption[]{{{caption} (continued)}}\\\\",
            r"\toprule",
            " & ".join(tex_escape(h) for h in headers) + r" \\",
            r"\midrule",
            r"\endhead",
            r"\midrule",
            rf"\multicolumn{{{len(headers)}}}{{r}}{{Continued on next page}} \\",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot",
            *table_rows(rows),
            r"\end{longtable}",
            "}",
        ]
    )
    if landscape:
        lines.append(r"\end{landscape}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def make_protocol_tables(dirs: dict[str, Path]) -> None:
    """Generate locked-protocol and endpoint-setting supplementary tables."""

    protocol_rows = [
        ["Dataset", "OpenADMET ExpansionRx", "Independent regression per endpoint"],
        ["Paper endpoints", list_join(PAPER_ENDPOINTS), "MGMB excluded from paper-level claims"],
        ["Split mode", "cluster", "Shared immutable splits"],
        ["Seeds", list_join(DEFAULT_SEEDS), "Matched across backends"],
        ["Acquisition methods", list_join([METHOD_LABELS[m] for m in METHODS]), "Random plus six non-random methods"],
        ["Initial labeled size", "200 for every paper endpoint", "Target-informed 12-bin train-pool label stratification; MGMB audit endpoint uses 64"],
        ["Acquisition size", DEFAULT_ACQ_SIZE, "Per AL round"],
        ["Maximum rounds", DEFAULT_MAX_ROUNDS, "MBPB seeds 0, 5, and 6 stop at round 9"],
        ["Target coverage", DEFAULT_TARGET_COVERAGE, "Validation-only conformal calibration"],
        ["Conformal bins", MAX_CONFORMAL_BINS, f"minimum bin size {MIN_CONFORMAL_BIN_SIZE}"],
        ["MC Dropout passes", f"acq={DEFAULT_MC_PASSES_ACQ}; eval={DEFAULT_MC_PASSES_EVAL}", "Dropout active at inference"],
        ["Deep Ensemble size", DEEP_ENSEMBLE_SIZE, "Deterministic eval() inference"],
        ["Shortlist multiplier", SHORTLIST_MULTIPLIER, "Used for expensive acquisition scoring"],
    ]
    write_simple_table(
        dirs["tex"] / "protocol_table.tex",
        "Locked benchmark protocol.",
        "tab:supp_protocol",
        ["Item", "Value", "Note"],
        protocol_rows,
        "p{0.20\\linewidth}p{0.36\\linewidth}p{0.36\\linewidth}",
    )

    endpoint_rows = []
    for spec in ENDPOINT_SPECS:
        status = (
            "included"
            if spec.label in PAPER_ENDPOINTS
            else "excluded"
        )
        aliases = list_join(spec.aliases) if spec.aliases else "--"
        endpoint_rows.append(
            [
                spec.label,
                aliases,
                UNITS.get(spec.label, "--"),
                spec.initial_size,
                display_transform(spec.target_transform),
                spec.calibration,
                status,
            ]
        )
    write_longtable(
        dirs["tex"] / "endpoint_protocol_table.tex",
        "Endpoint settings and inclusion status.",
        "tab:supp_endpoint_protocol",
        ["Endpoint", "Aliases", "Units", "Initial n", "Target transform", "Calibration", "Status"],
        endpoint_rows,
        "p{0.14\\linewidth}p{0.18\\linewidth}p{0.08\\linewidth}p{0.06\\linewidth}p{0.13\\linewidth}p{0.14\\linewidth}p{0.18\\linewidth}",
    )


def make_split_tables(dirs: dict[str, Path], split_sizes: pd.DataFrame) -> None:
    """Generate split-size summary and per-seed split audit tables."""

    rows = []
    for _, r in split_sizes.iterrows():
        rows.append(
            [
                r["endpoint"],
                r["seed"],
                r["included"],
                r["train_pool_size"],
                r["validation_size"],
                r["test_size"],
                r["initial_labeled_size"],
                r["cluster_count"],
                display_transform(r["target_transform"]),
                r["calibration"],
            ]
        )
    write_longtable(
        dirs["tex"] / "split_sizes_table.tex",
        "Per-endpoint and per-seed split sizes.",
        "tab:supp_split_sizes",
        ["Endpoint", "Seed", "Included", "Train pool", "Validation", "Test", "Initial", "Clusters", "Transform", "Calibration"],
        rows,
        "p{0.15\\linewidth}p{0.04\\linewidth}p{0.06\\linewidth}p{0.08\\linewidth}p{0.08\\linewidth}p{0.06\\linewidth}p{0.06\\linewidth}p{0.06\\linewidth}p{0.16\\linewidth}p{0.15\\linewidth}",
        landscape=True,
    )


def make_completeness_tables(
    dirs: dict[str, Path],
    audit: pd.DataFrame,
    missing_summary: pd.DataFrame,
) -> None:
    """Generate backend artifact completeness tables."""

    audit_rows = []
    for _, r in audit.iterrows():
        audit_rows.append([
            display_backend(r["backend"]),
            display_kind(r["kind"]),
            r["observed"],
            r["expected"],
            r["missing"],
        ])
    write_simple_table(
        dirs["tex"] / "completeness_audit_table.tex",
        "Completeness audit for final matched outputs.",
        "tab:supp_completeness",
        ["Backend", "Output kind", "Observed", "Expected", "Missing"],
        audit_rows,
        "llrrr",
    )

    rows = []
    for _, r in missing_summary.iterrows():
        rows.append(
            [
                display_backend(r["backend"]),
                display_kind(r["kind"]),
                r["endpoint"],
                r["round"],
                r["seeds"],
                r["methods"],
                r["n_missing"],
            ]
        )
    write_simple_table(
        dirs["tex"] / "missing_rounds_table.tex",
        "Matched missing outputs. Missing records are paired across backends.",
        "tab:supp_missing_rounds",
        ["Backend", "Kind", "Endpoint", "Round", "Seeds", "Methods", "Missing"],
        rows,
        "p{0.13\\linewidth}p{0.20\\linewidth}p{0.10\\linewidth}p{0.05\\linewidth}p{0.12\\linewidth}p{0.22\\linewidth}p{0.06\\linewidth}",
    )


def bootstrap_table_rows(df: pd.DataFrame, method_col: str) -> list[list[object]]:
    """Convert paired-bootstrap rows into compact LaTeX table rows."""

    metric_order = {m: i for i, m in enumerate(METRICS)}
    method_order = {m: i for i, m in enumerate(METHODS)}
    endpoint_order = {m: i for i, m in enumerate(PAPER_ENDPOINTS)}
    df = df.copy()
    df["_endpoint_order"] = df["endpoint"].map(endpoint_order)
    df["_method_order"] = df[method_col].map(method_order)
    df["_metric_order"] = df["metric"].map(metric_order)
    df = df.sort_values(["_endpoint_order", "_method_order", "_metric_order"])
    rows = []
    for _, r in df.iterrows():
        rows.append(
            [
                r["endpoint"],
                METHOD_LABELS.get(r[method_col], r[method_col]),
                r["metric"],
                fmt_float(r["mean_observed_delta"], signed=True),
                f"[{fmt_float(r['ci_low'], signed=True)}, {fmt_float(r['ci_high'], signed=True)}]",
                fmt_float(r["raw_p_value"], digits=4),
                fmt_float(r["bh_q_value"], digits=4),
                str(r["raw_decision"]),
                str(r["bh_decision"]),
                f"{int(r['n_seeds'])}/{int(r['n_seed_resamples'])}",
                f"{int(r['min_round'])}-{int(r['max_round'])}",
            ]
        )
    return rows


def plot_paired_seed_rmse_distributions(
    paired_seed: pd.DataFrame, fig_dir: Path
) -> list[Path]:
    """Plot all paired final-RMSE seed differences by endpoint and backend."""

    paths = []
    method_order = NON_RANDOM_METHODS
    for backend, backend_label, _ in BACKENDS:
        data = paired_seed[
            (paired_seed["comparison_type"] == "within")
            & (paired_seed["backend"] == backend)
            & (paired_seed["metric"] == "RMSE")
            & (paired_seed["round_label"] == "final")
        ].copy()
        fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), constrained_layout=True)
        for ax, endpoint in zip(axes.flat, PAPER_ENDPOINTS):
            sub = data[data["endpoint"] == endpoint]
            values = [
                sub.loc[sub["compare_method"] == method, "observed_delta"].to_numpy()
                for method in method_order
            ]
            ax.axhline(0.0, color="#555555", linewidth=0.8, linestyle="--")
            ax.boxplot(values, positions=np.arange(len(method_order)), widths=0.55,
                       showfliers=False, medianprops={"color": "black"})
            for i, (method, vals) in enumerate(zip(method_order, values)):
                jitter = np.linspace(-0.16, 0.16, len(vals)) if len(vals) else []
                ax.scatter(i + jitter, vals, s=10, alpha=0.7,
                           color=METHOD_COLORS[method], zorder=3)
            ax.set_title(endpoint, fontsize=9)
            ax.set_xticks(np.arange(len(method_order)))
            ax.set_xticklabels([METHOD_LABELS[m] for m in method_order], rotation=45,
                               ha="right", fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
            ax.set_ylabel(r"Paired seed $\Delta$RMSE", fontsize=8)
        fig.suptitle(f"{backend_label}: paired final-RMSE seed differences vs random", fontsize=12)
        path = fig_dir / f"paired_seed_rmse_distributions_{backend}.png"
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def make_paired_tables(dirs: dict[str, Path], paired_dir: Path) -> None:
    """Generate full within-backend and cross-backend bootstrap tables."""

    paired_specs = [
        (
            "within_mc_dropout_mean_bootstrap.csv",
            "within_mc_dropout_full_bootstrap.tex",
            "Within-backend paired bootstrap versus random: MC Dropout.",
            "tab:supp_within_mc_dropout_full",
            "compare_method",
        ),
        (
            "within_deep_ensemble_mean_bootstrap.csv",
            "within_deep_ensemble_full_bootstrap.tex",
            "Within-backend paired bootstrap versus random: Deep Ensemble.",
            "tab:supp_within_deep_ensemble_full",
            "compare_method",
        ),
        (
            "cross_backend_mean_bootstrap.csv",
            "cross_backend_full_bootstrap.tex",
            "Cross-backend paired bootstrap. Delta is Deep Ensemble minus MC Dropout.",
            "tab:supp_cross_backend_full",
            "method",
        ),
    ]
    headers = ["Endpoint", "Method", "Metric", "Delta", "95 percent seed CI", "Raw p", "BH q", "Raw decision", "BH decision", "Seeds/B", "Rounds"]
    for csv_name, tex_name, caption, label, method_col in paired_specs:
        df = pd.read_csv(paired_dir / csv_name)
        write_longtable(
            dirs["tex"] / tex_name,
            caption,
            label,
            headers,
            bootstrap_table_rows(df, method_col),
            "p{0.12\\linewidth}p{0.10\\linewidth}p{0.05\\linewidth}p{0.07\\linewidth}p{0.14\\linewidth}p{0.06\\linewidth}p{0.06\\linewidth}p{0.09\\linewidth}p{0.09\\linewidth}p{0.07\\linewidth}p{0.06\\linewidth}",
            landscape=True,
            fontsize=r"\tiny",
        )

    within_summary, cross_summary = build_significance_summaries(paired_dir)
    within_rows = []
    for _, r in within_summary.iterrows():
        within_rows.append(
            [
                display_backend(r["backend"]),
                METHOD_LABELS.get(r["method"], r["method"]),
                r["metric"],
                int(r["improves"]),
                int(r["worsens"]),
                int(r["not significant"]),
            ]
        )
    write_longtable(
        dirs["tex"] / "within_significance_summary_table.tex",
        "Within-backend BH-adjusted improve/worsen counts by method and metric.",
        "tab:supp_within_significance_summary",
        ["Backend", "Method", "Metric", "Improves", "Worsens", "Not significant"],
        within_rows,
        "p{0.16\\linewidth}p{0.16\\linewidth}p{0.12\\linewidth}p{0.09\\linewidth}p{0.09\\linewidth}p{0.13\\linewidth}",
    )

    cross_rows = []
    for _, r in cross_summary.iterrows():
        cross_rows.append(
            [
                METHOD_LABELS.get(r["method"], r["method"]),
                r["metric"],
                int(r["improves"]),
                int(r["worsens"]),
                int(r["not significant"]),
            ]
        )
    write_longtable(
        dirs["tex"] / "cross_significance_summary_table.tex",
        "Cross-backend BH-adjusted counts by method and metric. Improves favors Deep Ensemble.",
        "tab:supp_cross_significance_summary",
        ["Method", "Metric", "Deep Ensemble better", "MC Dropout better", "Not significant"],
        cross_rows,
        "p{0.18\\linewidth}p{0.14\\linewidth}p{0.15\\linewidth}p{0.13\\linewidth}p{0.15\\linewidth}",
    )


def make_actionability_tables(
    dirs: dict[str, Path],
    actionability_dir: Path,
    method_summary: pd.DataFrame,
) -> None:
    """Generate actionability summary tables for the supplementary material."""

    endpoint = pd.read_csv(actionability_dir / "endpoint_actionability_summary.csv")
    endpoint_rows = []
    for _, r in endpoint.iterrows():
        endpoint_rows.append(
            [
                display_backend(r["backend"]),
                r["endpoint"],
                r["qualitative_label"],
                fmt_float(r["median_epistemic_abs_error_spearman"]),
                fmt_float(r["median_top_decile_error_ratio"]),
                fmt_float(r["median_next_delta_rmse_vs_random"], signed=True),
                fmt_float(r["median_final_delta_rmse_vs_random"], signed=True),
                int(r["final_rmse_sig_wins"]),
                int(r["final_rmse_sig_losses"]),
            ]
        )
    write_longtable(
        dirs["tex"] / "endpoint_actionability_table.tex",
        "Endpoint-level actionability diagnostics. Labels are descriptive, not inferential tests.",
        "tab:supp_endpoint_actionability",
        ["Backend", "Endpoint", "Label", "rho", "Top-decile ratio", "Next Delta RMSE", "Final Delta RMSE", "Wins", "Losses"],
        endpoint_rows,
        "p{0.12\\linewidth}p{0.16\\linewidth}p{0.17\\linewidth}p{0.06\\linewidth}p{0.10\\linewidth}p{0.10\\linewidth}p{0.10\\linewidth}p{0.05\\linewidth}p{0.05\\linewidth}",
        landscape=True,
        fontsize=r"\tiny",
    )

    method_rows = []
    for _, r in method_summary.iterrows():
        method_rows.append(
            [
                display_backend(r["backend"]),
                r["endpoint"],
                METHOD_LABELS.get(r["method"], r["method"]),
                int(r["n_cells"]),
                fmt_float(r["median_pre_acq_epistemic_abs_error_spearman"]),
                fmt_float(r["median_pre_acq_top_decile_error_ratio"]),
                fmt_float(r["median_next_delta_rmse_vs_random"], signed=True),
                fmt_float(r["median_final_delta_rmse_vs_random"], signed=True),
                fmt_float(r["median_cluster_coverage_ratio_minus_random"], signed=True),
                fmt_float(r["median_tail_fraction_minus_random"], signed=True),
                fmt_float(r["median_aleatoric_fraction_mean_minus_random"], signed=True),
            ]
        )
    write_longtable(
        dirs["tex"] / "method_actionability_summary_table.tex",
        "Method-level actionability diagnostics by backend and endpoint.",
        "tab:supp_method_actionability",
        ["Backend", "Endpoint", "Method", "n", "rho", "Top-decile ratio", "Next Delta RMSE", "Final Delta RMSE", "Delta cluster cov.", "Delta tail", "Delta aleatoric"],
        method_rows,
        "p{0.10\\linewidth}p{0.14\\linewidth}p{0.11\\linewidth}p{0.04\\linewidth}p{0.06\\linewidth}p{0.09\\linewidth}p{0.09\\linewidth}p{0.09\\linewidth}p{0.09\\linewidth}p{0.08\\linewidth}p{0.09\\linewidth}",
        landscape=True,
        fontsize=r"\tiny",
    )


def make_compute_tables(
    dirs: dict[str, Path],
    method_compute: pd.DataFrame,
    full_compute: pd.DataFrame,
) -> None:
    """Generate compute accounting tables for backend and method comparisons."""

    method_rows = []
    for _, r in method_compute.iterrows():
        method_rows.append(
            [
                display_backend(r["backend"]),
                METHOD_LABELS.get(r["method"], r["method"]),
                int(r["endpoints"]),
                int(r["rounds_total"]),
                int(r["trained_models"]),
                int(r["eval_passes"]),
                int(r["acq_passes"]),
                fmt_float(r["wall_time_hours"], digits=2),
                fmt_float(r["mean_round_wall_time_sec"], digits=1),
            ]
        )
    write_longtable(
        dirs["tex"] / "compute_by_method_table.tex",
        "Aggregate compute by backend and acquisition method.",
        "tab:supp_compute_by_method",
        ["Backend", "Method", "Endpoints", "Rounds", "Trained models", "Eval passes", "Acq passes", "Wall h", "Mean s/round"],
        method_rows,
        "p{0.13\\linewidth}p{0.16\\linewidth}p{0.07\\linewidth}p{0.07\\linewidth}p{0.11\\linewidth}p{0.10\\linewidth}p{0.10\\linewidth}p{0.08\\linewidth}p{0.10\\linewidth}",
    )

    full_rows = []
    for _, r in full_compute.sort_values(["backend", "endpoint", "method"]).iterrows():
        full_rows.append(
            [
                display_backend(r["backend"]),
                r["endpoint"],
                METHOD_LABELS.get(r["method"], r["method"]),
                int(r["n_seeds"]),
                int(r["n_rounds_total"]),
                int(r["total_trained_models"]),
                int(r["total_inference_passes_eval"]),
                int(r["total_inference_passes_acq"]),
                fmt_float(r["wall_time_hours"], digits=2),
                fmt_float(r["mean_round_wall_time_sec"], digits=1),
            ]
        )
    write_longtable(
        dirs["tex"] / "compute_endpoint_method_table.tex",
        "Endpoint-by-method compute summary.",
        "tab:supp_compute_endpoint_method",
        ["Backend", "Endpoint", "Method", "Seeds", "Rounds", "Trained models", "Eval passes", "Acq passes", "Wall h", "Mean s/round"],
        full_rows,
        "p{0.10\\linewidth}p{0.15\\linewidth}p{0.11\\linewidth}p{0.05\\linewidth}p{0.06\\linewidth}p{0.10\\linewidth}p{0.10\\linewidth}p{0.09\\linewidth}p{0.07\\linewidth}p{0.08\\linewidth}",
        landscape=True,
        fontsize=r"\tiny",
    )


def make_artifact_index(dirs: dict[str, Path]) -> None:
    """Write an index table describing generated supplementary artifacts."""

    rows = [
        ["MC Dropout results", "Final composite output set", "Predictions, acquisitions, and metadata"],
        ["Deep Ensemble results", "Final composite output set", "Predictions, acquisitions, and metadata"],
        ["Shared splits", "Locked cluster splits", "Backend-neutral matching"],
        ["Paired analysis", "10 paired seeds; 10,000 seed-bootstrap resamples", "Exact sign-flip p-values and BH-adjusted q-values"],
        ["Actionability diagnostics", "Post-hoc diagnostic outputs", "Descriptive endpoint and method patterns"],
        ["Compute diagnostics", "Run metadata summaries", "Protocol-matched compute reporting"],
        ["Fixed-data Random Forest", "80 matched endpoint--seed fits", "Predictor-competitiveness check on random trajectories"],
        ["Supplementary figures", "Regenerated figure set", "Learning curves and diagnostics"],
        ["Supplementary tables", "Regenerated table set", "Split, completeness, bootstrap, and compute tables"],
        ["Schema validation", "Both backend schemas passed", "Rerun for this supplement"],
        ["Joint validation", "Matched backend checks passed", "Rerun for this supplement"],
    ]
    write_longtable(
        dirs["tex"] / "artifact_index_table.tex",
        "Evidence and validation index.",
        "tab:supp_artifact_index",
        ["Record", "Evidence/check", "Purpose/status"],
        rows,
        "p{0.24\\linewidth}p{0.34\\linewidth}p{0.34\\linewidth}",
    )


def load_fixed_data_rf_tables(baseline_root: Path) -> dict[str, pd.DataFrame]:
    """Load the fixed-data RF comparison and retain its machine-readable tables."""

    names = [
        "rf_metrics_by_endpoint_seed",
        "rf_vs_gnn_paired",
        "rf_vs_gnn_endpoint_summary",
    ]
    tables = {}
    for name in names:
        path = baseline_root / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing fixed-data RF artifact: {path}")
        tables[name] = pd.read_csv(path)
    return tables


def make_fixed_data_rf_table(dirs: dict[str, Path], summary: pd.DataFrame) -> None:
    """Write the compact endpoint-level RF-minus-GNN comparison table."""

    by_key = {
        (row.endpoint, row.gnn_backend, row.metric): row
        for row in summary.itertuples(index=False)
    }
    endpoint_labels = {
        "Caco-2 Papp A->B": "Caco-2 Papp A$\\to$B",
        "Caco-2 Permeability Efflux": "Caco-2 Efflux Ratio",
    }
    lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Fixed-data Random Forest minus GNN effects on the matched final random-trajectory labeled sets. Negative $\\Delta$ favors the Random Forest; positive $\\Delta$ favors the indicated GNN. Reported q-values use BH correction within the prespecified 16-test metric family; exact paired sign-flip raw p-values are retained in the accompanying CSV.}",
        "\\label{tab:supp_rf_fixed_data}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrrrrrrrr@{}}",
        "\\toprule",
        "& \\multicolumn{4}{c}{MC Dropout GNN} & \\multicolumn{4}{c}{Deep Ensemble GNN} \\\\",
        "\\cmidrule(lr){2-5} \\cmidrule(lr){6-9}",
        "Endpoint & $\\Delta$RMSE & q & $\\Delta$MAE & q & $\\Delta$RMSE & q & $\\Delta$MAE & q \\\\",
        "\\midrule",
    ]
    for endpoint in PAPER_ENDPOINTS:
        values = []
        for backend in ["mc_dropout", "deep_ensemble"]:
            for metric in ["RMSE", "MAE"]:
                row = by_key[(endpoint, backend, metric)]
                values.extend([
                    f"{float(row.mean_delta_rf_minus_gnn):+.3f}",
                    f"{float(row.bh_q_value):.4f}",
                ])
        label = endpoint_labels.get(endpoint, tex_escape(endpoint))
        lines.append(f"{label} & " + " & ".join(values) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
        "",
    ])
    (dirs["tex"] / "fixed_data_rf_comparison_table.tex").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def copy_actionability_figures(actionability_dir: Path, fig_dir: Path) -> list[Path]:
    """Copy paper-ready actionability figures into the supplementary figure set."""

    copied = []
    for src in sorted((actionability_dir / "figures").glob("*.png")):
        dst = fig_dir / src.name
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def write_manifest(
    dirs: dict[str, Path],
    roots: dict[str, Path],
    tables: dict[str, pd.DataFrame],
    figure_paths: list[Path],
) -> None:
    """Write a machine-readable manifest for generated supplementary artifacts."""

    manifest = {
        "source_roots": {k: v.as_posix() for k, v in roots.items()},
        "supplementary_root": dirs["root"].as_posix(),
        "tables": {
            name: {"rows": int(len(df)), "columns": list(df.columns)}
            for name, df in tables.items()
        },
        "figures": [p.as_posix() for p in figure_paths],
        "notes": [
            "Learning curves were regenerated from raw per-round prediction CSVs.",
            "MGMB is excluded from paper-level supplementary claims.",
            "MBPB seeds 0, 5, and 6 use matched final common round 9 where round 10 is absent.",
        ],
    }
    (dirs["root"] / "supplementary_artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for supplementary artifact generation."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mc_root", default="out_mc_dropout_paper_ready")
    parser.add_argument("--de_root", default="out_ensemble_paper_ready")
    parser.add_argument("--split_root", default="outputs_splits_final")
    parser.add_argument("--analysis_dir", default="analysis/final_paper_ready")
    parser.add_argument("--classical_rf_root", default="out_classical_rf_fixed_data")
    parser.add_argument(
        "--out_dir",
        default="analysis/final_paper_ready/supplementary",
    )
    return parser.parse_args()


def main() -> None:
    """Build supplementary figures, tables, snippets, and the artifact manifest."""

    args = parse_args()
    analysis_dir = Path(args.analysis_dir)
    out_dir = Path(args.out_dir)
    dirs = ensure_dirs(out_dir)
    roots = {
        "mc_dropout": Path(args.mc_root),
        "deep_ensemble": Path(args.de_root),
    }
    split_root = Path(args.split_root)
    paired_dir = analysis_dir / "paired_analysis"
    actionability_dir = analysis_dir / "actionability"
    compute_dir = analysis_dir / "compute"
    classical_rf_root = Path(args.classical_rf_root)

    print("[supplement] phase 1/7: raw prediction learning curves", flush=True)
    curves = build_learning_curve_data(roots)
    summary = summarize_learning_curves(curves)
    figure_paths = plot_learning_curves(summary, dirs["figures"])

    print("[supplement] phase 2/7: split and completeness tables", flush=True)
    split_sizes = read_split_sizes(split_root)
    audit, missing_keys, missing_summary = build_completeness_tables(roots)

    print("[supplement] phase 3/7: actionability, paired seeds, and compute summaries", flush=True)
    method_actionability = build_actionability_method_summary(actionability_dir)
    paired_seed = pd.read_csv(paired_dir / "all_comparisons_per_seed.csv")
    paired_seed_figures = plot_paired_seed_rmse_distributions(paired_seed, dirs["figures"])
    figure_paths.extend(paired_seed_figures)
    method_compute, full_compute = build_compute_method_summary(compute_dir)
    fixed_data_rf = load_fixed_data_rf_tables(classical_rf_root)
    copied_actionability = copy_actionability_figures(actionability_dir, dirs["figures"])
    figure_paths.extend(copied_actionability)

    print("[supplement] phase 4/7: CSV tables", flush=True)
    tables = {
        "learning_curve_round_metrics": curves,
        "learning_curve_summary": summary,
        "split_sizes": split_sizes,
        "completeness_audit": audit,
        "missing_expected_keys": missing_keys,
        "missing_rounds_summary": missing_summary,
        "method_actionability_summary": method_actionability,
        "paired_seed_differences": paired_seed,
        "compute_by_method": method_compute,
        "compute_endpoint_method": full_compute,
        **fixed_data_rf,
    }
    write_csv_tables(dirs, tables)

    print("[supplement] phase 5/7: TeX snippets", flush=True)
    make_protocol_tables(dirs)
    make_split_tables(dirs, split_sizes)
    make_completeness_tables(dirs, audit, missing_summary)
    make_paired_tables(dirs, paired_dir)
    make_actionability_tables(dirs, actionability_dir, method_actionability)
    make_compute_tables(dirs, method_compute, full_compute)
    make_fixed_data_rf_table(dirs, fixed_data_rf["rf_vs_gnn_endpoint_summary"])
    make_artifact_index(dirs)

    print("[supplement] phase 6/7: manifest", flush=True)
    write_manifest(
        dirs, {**roots, "classical_rf": classical_rf_root}, tables, figure_paths
    )

    print("[supplement] phase 7/7: done", flush=True)
    print(f"[supplement] raw curve rows: {len(curves)}")
    print(f"[supplement] curve summary rows: {len(summary)}")
    print(f"[supplement] figures: {len(figure_paths)}")
    print(f"[supplement] output: {out_dir}")


if __name__ == "__main__":
    main()

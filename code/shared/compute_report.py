#!/usr/bin/env python3
"""Compute-aware reporting for MC-Dropout and Deep Ensemble benchmark runs.

Reads run_meta.json files written by run_active_learning.py (and the analogous
MC-Dropout scripts) and produces a compute summary:

  - Total trained models per backend/endpoint/method.
  - Total inference passes per backend/endpoint/method.
  - Wall-clock time per round (if recorded in metadata).
  - Ensemble size and MC pass counts for each backend.

Important disclaimer printed in every report:

    The primary comparison is PROTOCOL-MATCHED, not compute-matched.
    Deep Ensemble (M=5) and MC-Dropout (1 model + stochastic passes) differ in
    per-round compute. Do not claim compute fairness without a separate
    compute-matched ablation.

Usage (CLI):
    python code/shared/compute_report.py \\
        --root_a out_mc_dropout_final --name_a MC-Dropout \\
        --root_b out_ensemble_final   --name_b Deep-Ensemble \\
        --out_dir /tmp/compute_report

    # Single root:
    python code/shared/compute_report.py \\
        --root_a out_ensemble_final --name_a Deep-Ensemble
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_DISCLAIMER = (
    "IMPORTANT: The primary comparison between backends is PROTOCOL-MATCHED, "
    "not compute-matched. Deep Ensemble (M members, deterministic inference) and "
    "MC-Dropout (1 model, stochastic passes) differ in per-round compute. "
    "Do not claim compute fairness or equivalence without running a separate "
    "compute-matched ablation and clearly labelling it as such."
)

_COMPUTE_NOTE = (
    "Compute counts are approximate. 'trained_models' = models trained/fine-tuned "
    "per round (M for Deep Ensemble, 1 for MC-Dropout). 'inference_passes_eval' = "
    "forward passes for test evaluation. 'inference_passes_acq' = forward passes "
    "for pool scoring (0 for random acquisition). Badge/coreset add extra embedding "
    "passes counted separately."
)


def _iter_run_meta(root: str) -> "list[dict[str, Any]]":
    """Return all run_meta dicts found recursively under root."""
    records: list[dict[str, Any]] = []
    for path in Path(root).rglob("*_run_meta.json"):
        try:
            with open(path, encoding="utf-8") as fh:
                rec = json.load(fh)
            rec["_meta_path"] = str(path)
            records.append(rec)
        except Exception as exc:
            print(f"[WARN] Could not read {path}: {exc}", file=sys.stderr)
    return records


def _derive_compute_fields(rec: dict[str, Any]) -> dict[str, Any]:
    """Derive compute fields that may be missing from older run_meta files."""
    backend = str(rec.get("backend", rec.get("uncertainty_backend", "unknown")))
    ensemble_size = int(rec.get("ensemble_size", 0) or 0)
    mc_passes_acq = int(rec.get("mc_passes_acq", 0) or 0)
    mc_passes_eval = int(rec.get("mc_passes_eval", 0) or 0)
    method = str(rec.get("method", "unknown"))

    # trained_models_this_round: recorded by new runs; derive for old runs.
    if "trained_models_this_round" in rec:
        trained = int(rec["trained_models_this_round"])
    elif "deep_ensemble" in backend or "ensemble" in backend:
        trained = max(1, ensemble_size)
    else:
        trained = 1  # MC-Dropout: one model per round

    # inference_passes_eval: recorded by new runs; derive for old runs.
    if "inference_passes_eval" in rec:
        inf_eval = int(rec["inference_passes_eval"])
    elif "deep_ensemble" in backend or "ensemble" in backend:
        inf_eval = max(1, ensemble_size)
    else:
        inf_eval = max(1, mc_passes_eval)

    # inference_passes_acq: recorded by new runs; derive for old runs.
    if "inference_passes_acq" in rec:
        inf_acq = int(rec["inference_passes_acq"])
    elif method == "random":
        inf_acq = 0
    elif "deep_ensemble" in backend or "ensemble" in backend:
        inf_acq = max(1, ensemble_size)
    else:
        inf_acq = max(1, mc_passes_acq)

    wall_time = float(rec.get("round_wall_time_sec", float("nan")))

    return {
        "backend": backend,
        "seed": rec.get("seed"),
        "endpoint": rec.get("endpoint"),
        "method": method,
        "round": rec.get("round"),
        "labeled": rec.get("labeled"),
        "ensemble_size": ensemble_size,
        "mc_passes_acq": mc_passes_acq,
        "mc_passes_eval": mc_passes_eval,
        "trained_models_this_round": trained,
        "inference_passes_eval": inf_eval,
        "inference_passes_acq": inf_acq,
        "round_wall_time_sec": wall_time,
    }


def summarise_compute(
    root: str,
    split_mode: str | None = None,
    endpoints: list[str] | None = None,
    seeds: list[int] | None = None,
    methods: list[str] | None = None,
) -> pd.DataFrame:
    """Read run_meta.json files under *root* and return a per-round DataFrame.

    Columns: backend, seed, endpoint, method, round, labeled, ensemble_size,
    mc_passes_acq, mc_passes_eval, trained_models_this_round,
    inference_passes_eval, inference_passes_acq, round_wall_time_sec.
    """
    records = _iter_run_meta(root)
    if not records:
        return pd.DataFrame()

    rows = []
    for rec in records:
        if split_mode and str(rec.get("split_mode", "")) != split_mode:
            continue
        row = _derive_compute_fields(rec)
        if endpoints and str(row["endpoint"]) not in endpoints:
            continue
        if seeds and row["seed"] not in seeds:
            continue
        if methods and str(row["method"]) not in methods:
            continue
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["backend", "endpoint", "method", "seed", "round"]
    ).reset_index(drop=True)


def aggregate_compute(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-round compute to per-backend/endpoint/method totals."""
    if df.empty:
        return pd.DataFrame()
    grp = df.groupby(["backend", "endpoint", "method"], sort=True)
    rows = []
    for (backend, endpoint, method), sub in grp:
        n_rounds = len(sub)
        n_seeds = sub["seed"].nunique()
        ensemble_size = sub["ensemble_size"].mode().iloc[0] if len(sub) else 0
        mc_passes_acq = sub["mc_passes_acq"].mode().iloc[0] if len(sub) else 0
        mc_passes_eval = sub["mc_passes_eval"].mode().iloc[0] if len(sub) else 0
        total_trained = int(sub["trained_models_this_round"].sum())
        total_inf_eval = int(sub["inference_passes_eval"].sum())
        total_inf_acq = int(sub["inference_passes_acq"].sum())
        wall_vals = sub["round_wall_time_sec"].dropna()
        total_wall = float(wall_vals.sum()) if len(wall_vals) else float("nan")
        mean_wall = float(wall_vals.mean()) if len(wall_vals) else float("nan")
        rows.append({
            "backend": backend,
            "endpoint": endpoint,
            "method": method,
            "n_seeds": n_seeds,
            "n_rounds_total": n_rounds,
            "ensemble_size": ensemble_size,
            "mc_passes_acq": mc_passes_acq,
            "mc_passes_eval": mc_passes_eval,
            "total_trained_models": total_trained,
            "total_inference_passes_eval": total_inf_eval,
            "total_inference_passes_acq": total_inf_acq,
            "total_wall_time_sec": total_wall,
            "mean_round_wall_time_sec": mean_wall,
        })
    return pd.DataFrame(rows)


def render_compute_report(
    agg_a: pd.DataFrame,
    name_a: str,
    agg_b: pd.DataFrame | None = None,
    name_b: str | None = None,
) -> str:
    """Return a human-readable compute report string."""
    lines: list[str] = []
    sep = "=" * 72

    lines.append(sep)
    lines.append("COMPUTE-AWARE BENCHMARK REPORT")
    lines.append(sep)
    lines.append("")
    lines.append(_DISCLAIMER)
    lines.append("")
    lines.append(_COMPUTE_NOTE)
    lines.append("")

    def _render_side(agg: pd.DataFrame, name: str) -> None:
        lines.append(sep)
        lines.append(f"Backend: {name}")
        lines.append(sep)
        if agg.empty:
            lines.append("  (no run_meta.json files found)")
            lines.append("")
            return
        # summary by method
        for method, sub in agg.groupby("method"):
            lines.append(f"  method={method}")
            for _, row in sub.iterrows():
                wall_str = (
                    f"{row['total_wall_time_sec']:.0f}s total / "
                    f"{row['mean_round_wall_time_sec']:.1f}s/round"
                    if not np.isnan(row["total_wall_time_sec"])
                    else "wall_time=N/A (older run_meta without timing)"
                )
                lines.append(
                    f"    endpoint={row['endpoint']}  "
                    f"n_seeds={row['n_seeds']}  "
                    f"rounds_total={row['n_rounds_total']}  "
                    f"trained_models={row['total_trained_models']}  "
                    f"inf_passes_eval={row['total_inference_passes_eval']}  "
                    f"inf_passes_acq={row['total_inference_passes_acq']}  "
                    f"ensemble_size={row['ensemble_size']}  "
                    f"mc_passes_eval={row['mc_passes_eval']}  "
                    f"mc_passes_acq={row['mc_passes_acq']}  "
                    f"{wall_str}"
                )
        lines.append("")

    _render_side(agg_a, name_a)
    if agg_b is not None and name_b is not None:
        _render_side(agg_b, name_b)

    if agg_b is not None and not agg_a.empty and not agg_b.empty:
        lines.append(sep)
        lines.append("Cross-backend compute ratio (B / A per matched method+endpoint)")
        lines.append(sep)
        merged = agg_a.merge(
            agg_b,
            on=["endpoint", "method"],
            suffixes=(f"_{name_a}", f"_{name_b}"),
            how="inner",
        )
        for _, row in merged.iterrows():
            col_a = f"total_trained_models_{name_a}"
            col_b = f"total_trained_models_{name_b}"
            if col_a in row and col_b in row and row[col_a] > 0:
                ratio = row[col_b] / row[col_a]
                lines.append(
                    f"  endpoint={row['endpoint']}  method={row['method']}  "
                    f"trained_models_ratio={ratio:.2f}x  "
                    f"({name_b}={row[col_b]}  {name_a}={row[col_a]})"
                )
        lines.append("")
        lines.append(
            "NOTE: Ratio > 1.0 means the second backend trains/infers more models "
            "per round. This is expected when comparing M=5 Deep Ensemble to "
            "M=1 MC-Dropout. A ratio ≠ 1 does NOT imply the comparison is unfair — "
            "it reflects the different design of each backend."
        )
        lines.append("")

    lines.append(sep)
    lines.append("END OF COMPUTE REPORT")
    lines.append(sep)
    return "\n".join(lines)


def run_report(
    root_a: str,
    name_a: str,
    root_b: str | None = None,
    name_b: str | None = None,
    split_mode: str | None = None,
    endpoints: list[str] | None = None,
    seeds: list[int] | None = None,
    methods: list[str] | None = None,
    out_dir: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Run compute reporting for one or two backend roots.

    Returns (agg_a, agg_b). agg_b is None if root_b is not provided.
    Saves CSV and text report to out_dir if provided.
    """
    df_a = summarise_compute(root_a, split_mode=split_mode,
                             endpoints=endpoints, seeds=seeds, methods=methods)
    agg_a = aggregate_compute(df_a)

    df_b: pd.DataFrame | None = None
    agg_b: pd.DataFrame | None = None
    if root_b is not None:
        df_b = summarise_compute(root_b, split_mode=split_mode,
                                 endpoints=endpoints, seeds=seeds, methods=methods)
        agg_b = aggregate_compute(df_b)

    report_text = render_compute_report(agg_a, name_a, agg_b, name_b)
    print(report_text, flush=True)

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        agg_a.to_csv(os.path.join(out_dir, f"compute_agg_{name_a}.csv"), index=False)
        df_a.to_csv(os.path.join(out_dir, f"compute_per_round_{name_a}.csv"), index=False)
        if agg_b is not None and df_b is not None:
            agg_b.to_csv(os.path.join(out_dir, f"compute_agg_{name_b}.csv"), index=False)
            df_b.to_csv(os.path.join(out_dir, f"compute_per_round_{name_b}.csv"), index=False)
        report_path = os.path.join(out_dir, "compute_report.txt")
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write(report_text)
            fh.write("\n")
        print(f"[compute_report] saved to {out_dir}", flush=True)

    return agg_a, agg_b


def main() -> None:
    """CLI entrypoint for writing compute-aware benchmark summaries."""

    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root_a", required=True, help="First backend output root.")
    ap.add_argument("--name_a", default="backend_a", help="Label for root_a.")
    ap.add_argument("--root_b", default=None, help="Second backend output root (optional).")
    ap.add_argument("--name_b", default="backend_b", help="Label for root_b.")
    ap.add_argument("--split_mode", default=None)
    ap.add_argument("--endpoints", default=None,
                    help="Comma-separated endpoint filter (default: all).")
    ap.add_argument("--seeds", default=None,
                    help="Comma-separated seed filter (default: all).")
    ap.add_argument("--methods", default=None,
                    help="Comma-separated method filter (default: all).")
    ap.add_argument("--out_dir", default=None,
                    help="Directory to save CSV and text report.")
    args = ap.parse_args()

    endpoints = [e.strip() for e in args.endpoints.split(",")] if args.endpoints else None
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    methods = [m.strip() for m in args.methods.split(",")] if args.methods else None

    run_report(
        root_a=args.root_a,
        name_a=args.name_a,
        root_b=args.root_b,
        name_b=args.name_b if args.root_b else None,
        split_mode=args.split_mode,
        endpoints=endpoints,
        seeds=seeds,
        methods=methods,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()

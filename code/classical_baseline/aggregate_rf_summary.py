#!/usr/bin/env python3
"""Rebuild the across-seed summary tree for an RF active-learning output root.

The RF runner is sharded by (endpoint, seed) so the grid can be run in
parallel, which means no single process sees every seed. This script walks the
per-trajectory ``outputs/<split_mode>/seed*/<endpoint>/<method>/metrics.csv``
files and writes the same ``outputs_summary/<split_mode>/<endpoint>/<method>/
metrics_mean_std.csv`` layout the GNN roots use.

It also reports completeness, so an incomplete grid is visible rather than
silently averaged over fewer seeds.
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd

SUMMARY_METRICS = (
    "RMSE", "MAE", "PICP95", "AvgIntWidth", "NLL", "ACE95",
    "labeled", "raw_picp95_test", "raw_avg_width_test", "raw_picp95_val",
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_root", required=True)
    p.add_argument("--split_mode", default="cluster")
    p.add_argument("--expected_seeds", type=int, default=10)
    args = p.parse_args()

    base = os.path.join(args.out_root, "outputs", args.split_mode)
    if not os.path.isdir(base):
        print(f"[aggregate] no such directory: {base}")
        return 2

    # (endpoint, method) -> {seed: DataFrame}
    collected: dict[tuple[str, str], dict[int, pd.DataFrame]] = defaultdict(dict)
    for seed_dir in sorted(os.listdir(base)):
        if not seed_dir.startswith("seed"):
            continue
        try:
            seed = int(seed_dir[len("seed"):])
        except ValueError:
            continue
        seed_path = os.path.join(base, seed_dir)
        for endpoint in sorted(os.listdir(seed_path)):
            ep_path = os.path.join(seed_path, endpoint)
            if not os.path.isdir(ep_path):
                continue
            for method in sorted(os.listdir(ep_path)):
                mpath = os.path.join(ep_path, method, "metrics.csv")
                if os.path.isfile(mpath):
                    collected[(endpoint, method)][seed] = pd.read_csv(mpath)

    if not collected:
        print(f"[aggregate] found no metrics.csv under {base}")
        return 2

    incomplete: list[str] = []
    written = 0
    for (endpoint, method), per_seed in sorted(collected.items()):
        n_seeds = len(per_seed)
        if n_seeds != args.expected_seeds:
            incomplete.append(
                f"{endpoint}/{method}: {n_seeds}/{args.expected_seeds} seeds "
                f"(have {sorted(per_seed)})"
            )
        frames = [per_seed[s] for s in sorted(per_seed)]
        rounds_all = sorted({int(r) for df in frames for r in df["round"].values})
        rows = []
        for r in rounds_all:
            metric_rows = [df[df["round"] == r].iloc[0] for df in frames if (df["round"] == r).any()]
            if not metric_rows:
                continue
            entry: dict[str, object] = {"round": r, "n_seeds": len(metric_rows)}
            for mk in SUMMARY_METRICS:
                if mk not in metric_rows[0]:
                    continue
                vals = np.array([float(row[mk]) for row in metric_rows], dtype=np.float64)
                entry[f"{mk}_mean"] = float(np.mean(vals))
                entry[f"{mk}_std"] = float(np.std(vals, ddof=0))
            rows.append(entry)
        if not rows:
            continue
        sdir = os.path.join(args.out_root, "outputs_summary", args.split_mode, endpoint, method)
        os.makedirs(sdir, exist_ok=True)
        pd.DataFrame(rows).sort_values("round").to_csv(
            os.path.join(sdir, "metrics_mean_std.csv"), index=False
        )
        written += 1

    print(f"[aggregate] wrote {written} summary files for {args.out_root}")
    if incomplete:
        print(f"[aggregate] INCOMPLETE ({len(incomplete)} endpoint/method pairs):")
        for line in incomplete[:30]:
            print(f"  {line}")
        if len(incomplete) > 30:
            print(f"  ... and {len(incomplete) - 30} more")
        return 1
    print(f"[aggregate] all pairs complete at {args.expected_seeds} seeds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

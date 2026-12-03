#!/usr/bin/env python3
"""Audit the effective rank of saved Deep-Ensemble covariance acquisitions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


METHODS = ("covdrop", "batchbald")


def audit(root: Path, threshold: float) -> dict[str, object]:
    results: dict[str, object] = {"threshold": threshold, "methods": {}}
    for method in METHODS:
        paths = sorted(root.glob(f"seed*/*/{method}/round*_selected.csv"))
        if not paths:
            raise FileNotFoundError(f"No {method} acquisition CSVs under {root}")

        batches = selected = below = zero = four = 0
        above_counts: list[int] = []
        for path in paths:
            with path.open(newline="") as handle:
                reader = csv.DictReader(handle)
                if not reader.fieldnames or "conditional_variance" not in reader.fieldnames:
                    raise ValueError(f"Missing conditional_variance: {path}")
                variances = [float(row["conditional_variance"]) for row in reader]
            if not variances:
                raise ValueError(f"Empty acquisition batch: {path}")
            batches += 1
            selected += len(variances)
            n_above = sum(value > threshold for value in variances)
            above_counts.append(n_above)
            four += n_above == 4
            below += sum(value <= threshold for value in variances)
            zero += sum(value == 0 for value in variances)

        results["methods"][method] = {
            "batches": batches,
            "selected": selected,
            "batches_with_four_above_threshold": four,
            "selected_at_or_below_threshold": below,
            "fraction_at_or_below_threshold": below / selected,
            "selected_exactly_zero": zero,
            "min_above_threshold_per_batch": min(above_counts),
            "max_above_threshold_per_batch": max(above_counts),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("out_ensemble_paper_ready/outputs_acquisition/cluster"),
    )
    parser.add_argument("--threshold", type=float, default=1e-12)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.threshold), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

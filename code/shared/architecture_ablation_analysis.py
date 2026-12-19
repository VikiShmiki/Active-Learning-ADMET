#!/usr/bin/env python3
"""Validate the targeted architecture study and summarize paired seed effects."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

ENDPOINTS = ("KSOL", "HLM CLint")
VARIANTS = ("fusion", "graph", "fingerprint", "descriptors", "single_head")
METHODS = ("random", "epistemic")
ROUNDS = list(range(11))
METRICS = ["train_RMSE", "validation_RMSE", "RMSE"]


def read_ordered(path, rank):
    return pd.read_csv(path).sort_values(rank)[["smiles"]].reset_index(drop=True)


def collect(root: Path) -> pd.DataFrame:
    curves = []
    for seed, endpoint in product(range(5), ENDPOINTS):
        key = Path("cluster") / f"seed{seed}" / endpoint
        reference_initial = None
        reference_random = {}
        reference_test = {}
        for variant, method in product(VARIANTS, METHODS):
            cell = root / f"seed{seed}" / endpoint / variant
            metrics = pd.read_csv(cell / "outputs" / key / method / "metrics.csv")
            metrics = metrics.sort_values("round")
            if metrics["round"].tolist() != ROUNDS:
                raise ValueError(f"Incomplete rounds for {cell}/{method}")
            if metrics["labeled"].tolist() != [200 + 48 * r for r in ROUNDS]:
                raise ValueError(f"Unexpected budget for {cell}/{method}")
            if not np.isfinite(metrics[METRICS].to_numpy()).all():
                raise ValueError(f"Nonfinite RMSE for {cell}/{method}")

            acquisition = cell / "outputs_acquisition" / key / method
            initial = read_ordered(acquisition / "round0_initial_labeled.csv", "selection_rank")
            if reference_initial is None:
                reference_initial = initial
            pd.testing.assert_frame_equal(reference_initial, initial)
            for r in ROUNDS:
                name = f"round{r}_run_meta.json"
                meta = json.loads((cell / "metadata" / key / method / name).read_text())
                if (meta["architecture_variant"], meta["transform_fit_scope"]) != (variant, "initial_labeled"):
                    raise ValueError(f"Protocol mismatch: {cell}/{method}/{name}")
                prediction = cell / "outputs_predictions" / key / method / f"round{r}_test_predictions.csv"
                keys = pd.read_csv(prediction, usecols=["test_idx", "smiles", "y_true"])
                keys = keys.sort_values("test_idx").reset_index(drop=True)
                pd.testing.assert_frame_equal(reference_test.setdefault(r, keys), keys)
                if r and method == "random":
                    batch = read_ordered(acquisition / f"round{r}_selected.csv", "selection_rank")
                    pd.testing.assert_frame_equal(reference_random.setdefault(r, batch), batch)
            curves.append(metrics.assign(seed=seed, endpoint=endpoint, variant=variant, method=method))
    return pd.concat(curves, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_root", type=Path, default=Path("out_architecture_ablation"))
    parser.add_argument("--out_dir", type=Path, default=Path("analysis/architecture_ablation"))
    args = parser.parse_args()

    curves = collect(args.run_root)
    keys = ["endpoint", "seed", "variant"]
    means = (curves[curves["round"] > 0].groupby(keys + ["method"])["RMSE"].mean()
             .unstack("method"))
    effects = means.assign(epistemic_minus_random=means["epistemic"] - means["random"])
    reference = effects.xs("fusion", level="variant")["epistemic_minus_random"]
    effects = effects.join(reference.rename("fused_effect"), on=["endpoint", "seed"])
    effects["change_from_fusion"] = effects["epistemic_minus_random"] - effects["fused_effect"]
    summary = effects.groupby(["endpoint", "variant"]).agg(
        n_seeds=("epistemic_minus_random", "size"),
        acquisition_effect_mean=("epistemic_minus_random", "mean"),
        acquisition_effect_std=("epistemic_minus_random", "std"),
        change_from_fusion_mean=("change_from_fusion", "mean"),
        change_from_fusion_min=("change_from_fusion", "min"),
        change_from_fusion_max=("change_from_fusion", "max"),
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    curves.to_csv(args.out_dir / "learning_curves.csv", index=False)
    effects.to_csv(args.out_dir / "per_seed_effects.csv")
    summary.to_csv(args.out_dir / "descriptive_summary.csv")
    print(f"Validated {len(curves)} round records and summarized {len(effects)} paired effects.")


if __name__ == "__main__":
    main()

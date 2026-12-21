#!/usr/bin/env python3
"""Validate the targeted architecture study and summarize paired seed effects."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer

ENDPOINTS = ("KSOL", "HLM CLint")
TARGET_TRANSFORMS = {"KSOL": "identity", "HLM CLint": "yeo_johnson"}
RMSE_UNITS = {"KSOL": r"$\mu$M", "HLM CLint": "mL/min/kg"}
SEEDS = tuple(range(5))
VARIANTS = ("fusion", "graph", "fingerprint", "descriptors", "single_head")
VARIANT_NAMES = ("Fusion", "Graph only", "Fingerprint only", "Descriptors only", "Single mean head")
METHODS = ("random", "epistemic")
ROUNDS = list(range(11))
METRICS = ["train_RMSE", "validation_RMSE", "RMSE"]


def read_ordered(path, rank, columns):
    return (pd.read_csv(path, usecols=[rank, *columns]).sort_values(rank)[columns]
            .reset_index(drop=True))


def collect(root: Path, split_root: Path, seeds=SEEDS) -> pd.DataFrame:
    curves = []
    initial_columns = ["smiles", "y_true"]
    test_columns = ["test_idx", "smiles", "y_true"]
    acquisition_columns = ["pool_idx", "smiles", "true_label"]
    for seed, endpoint in product(seeds, ENDPOINTS):
        key = Path("cluster") / f"seed{seed}" / endpoint
        split = split_root / key
        reference_initial = read_ordered(split / "initial_labeled.csv", "initial_order", initial_columns)
        reference_test = pd.read_csv(split / "test.csv", usecols=test_columns).sort_values(
            "test_idx"
        ).reset_index(drop=True)[test_columns]
        transform_family = TARGET_TRANSFORMS[endpoint]
        test_targets = reference_test[["y_true"]].to_numpy(dtype=np.float64)
        if transform_family == "yeo_johnson":
            transformer = PowerTransformer(method="yeo-johnson", standardize=True)
            transformer.fit(reference_initial[["y_true"]].to_numpy(dtype=np.float64))
            test_targets = transformer.transform(test_targets)
        pool = pd.read_csv(split / "train_pool.csv")
        pool = (pool[pool.initial_labeled == 0].sort_values("pool_order")
                .rename(columns={"train_pool_idx": "pool_idx", "y_true": "true_label"})
                .set_index("pool_idx", drop=False, verify_integrity=True))[acquisition_columns]
        expected_random = {}
        rng = np.random.default_rng(seed * 100000 + 9017)
        remaining = list(pool.index)
        for r in ROUNDS[1:]:
            expected_random[r] = [remaining[i] for i in rng.permutation(len(remaining))[:48]]
            chosen = set(expected_random[r])
            remaining = [idx for idx in remaining if idx not in chosen]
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
            initial = read_ordered(acquisition / "round0_initial_labeled.csv",
                                   "selection_rank", initial_columns)
            pd.testing.assert_frame_equal(reference_initial, initial, check_dtype=False)
            parameter_counts = set()
            selected = set()
            for r in ROUNDS:
                name = f"round{r}_run_meta.json"
                meta = json.loads((cell / "metadata" / key / method / name).read_text())
                expected = dict(architecture_variant=variant, transform_fit_scope="initial_labeled",
                                target_transform=transform_family,
                                seed=seed, endpoint=endpoint, method=method, split_mode="cluster",
                                backend="mc_dropout", round=r, initial_size=200, labeled=200 + 48*r,
                                acq_size=48, max_rounds=10, mc_passes_acq=96, mc_passes_eval=128)
                for field, value in expected.items():
                    if meta.get(field) != value:
                        raise ValueError(f"Protocol mismatch for {field}: {cell}/{method}/{name}")
                parameter_counts.add(meta["parameter_count"])
                prediction = cell / "outputs_predictions" / key / method / f"round{r}_test_predictions.csv"
                predictions = pd.read_csv(prediction, usecols=test_columns + ["y_pred", "y_true_t"])
                predictions = predictions.sort_values("test_idx").reset_index(drop=True)
                pd.testing.assert_frame_equal(reference_test, predictions[test_columns], check_dtype=False)
                np.testing.assert_allclose(predictions.y_true_t, test_targets.ravel(), rtol=1e-8,
                                           atol=1e-8, err_msg=f"Target transform mismatch: {prediction}")
                rmse = np.sqrt(np.mean((predictions.y_pred - predictions.y_true)**2))
                if not np.isclose(rmse, metrics.iloc[r]["RMSE"], rtol=1e-8, atol=1e-8):
                    raise ValueError(f"Test RMSE mismatch: {prediction}")
                if r:
                    batch = read_ordered(acquisition / f"round{r}_selected.csv", "selection_rank",
                                         acquisition_columns)
                    indices = batch.pool_idx.tolist()
                    if len(indices) != 48 or len(set(indices)) != 48 or selected.intersection(indices):
                        raise ValueError(f"Invalid acquisition batch: {cell}/{method}/round {r}")
                    pd.testing.assert_frame_equal(pool.loc[indices].reset_index(drop=True),
                                                  batch, check_dtype=False)
                    selected.update(indices)
                    if method == "random" and indices != expected_random[r]:
                        raise ValueError(f"Random acquisition mismatch: {cell}/round {r}")
            if len(parameter_counts) != 1 or min(parameter_counts) <= 0:
                raise ValueError(f"Inconsistent parameter counts: {cell}/{method}")
            curves.append(metrics.assign(seed=seed, endpoint=endpoint, variant=variant, method=method,
                                         parameter_count=parameter_counts.pop()))
    return pd.concat(curves, ignore_index=True)


def plot_curves(curves: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    colors = ("#222222", "#0072b2", "#009e73", "#d55e00", "#7e57a4")
    styles = ("-", "--", "-.", ":", "--")
    means = curves.groupby(["endpoint", "method", "variant", "round"])[METRICS].mean()
    for method in METHODS:
        fig, axes = plt.subplots(2, 3, figsize=(9, 5.2), sharex=True, sharey="row")
        for i, endpoint in enumerate(ENDPOINTS):
            endpoint_means = means.loc[endpoint]
            ymin = endpoint_means.min().min()
            ymax = endpoint_means.max().max()
            padding = max(0.05 * (ymax - ymin), 0.05)
            axes[i, 0].set_ylim(max(0, ymin - padding), ymax + padding)
            for j, (metric, split) in enumerate(zip(METRICS, ("Train", "Validation", "Test"))):
                ax = axes[i, j]
                for variant, name, color, style in zip(VARIANTS, VARIANT_NAMES, colors, styles):
                    series = endpoint_means.loc[(method, variant), metric]
                    ax.plot(series.index, series, label=name, color=color, linestyle=style, lw=1.5)
                ax.set_title(f"{endpoint} · {split}", fontsize=9)
                ax.set_xticks(range(0, 11, 2))
                ax.grid(axis="y", color="#dedede", lw=0.5)
                ax.set_axisbelow(True)
                ax.spines[["top", "right"]].set_visible(False)
            axes[i, 0].set_ylabel(f"RMSE ({RMSE_UNITS[endpoint]})")
        for ax in axes[-1]:
            ax.set_xlabel("Acquisition round")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
                   ncol=5, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0.065, 1, 1))
        fig.savefig(out / f"{method}_learning_curves.pdf", bbox_inches="tight")
        plt.close(fig)


def summarize(curves: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["endpoint", "seed", "variant"]
    means = (curves[curves["round"] > 0].groupby(keys + ["method"])["RMSE"].mean()
             .unstack("method"))
    effects = means.assign(epistemic_minus_random=means["epistemic"] - means["random"])
    reference = effects.xs("fusion", level="variant")["epistemic_minus_random"]
    effects = effects.join(reference.rename("fused_effect"), on=["endpoint", "seed"])
    effects["change_from_fusion"] = effects["epistemic_minus_random"] - effects["fused_effect"]
    summary = effects.groupby(["endpoint", "variant"]).agg(
        n_seeds=("epistemic_minus_random", "size"),
        random_mean=("random", "mean"),
        epistemic_mean=("epistemic", "mean"),
        acquisition_effect_mean=("epistemic_minus_random", "mean"),
        acquisition_effect_std=("epistemic_minus_random", "std"),
        change_from_fusion_mean=("change_from_fusion", "mean"),
        change_from_fusion_min=("change_from_fusion", "min"),
        change_from_fusion_max=("change_from_fusion", "max"),
    )
    parameters = curves.groupby(["endpoint", "variant"])["parameter_count"]
    if (parameters.nunique() != 1).any():
        raise ValueError("Parameter counts vary within an endpoint and architecture")
    summary["parameter_count"] = parameters.first()
    return effects, summary


def write_effect_table(summary: pd.DataFrame, path: Path) -> None:
    rows = []
    for endpoint in ENDPOINTS:
        for i, (variant, name) in enumerate(zip(VARIANTS, VARIANT_NAMES)):
            row = summary.loc[endpoint, variant]
            spread = (f"[{row.change_from_fusion_min:.2f}, {row.change_from_fusion_max:.2f}]"
                      if variant != "fusion" else r"\textemdash")
            change = (f"{row.change_from_fusion_mean:.2f}"
                      if variant != "fusion" else r"\textemdash")
            rows.append(f"{endpoint if i == 0 else ''} & {name} & {int(row.parameter_count):,} & "
                        f"{row.random_mean:.2f} & "
                        f"{row.epistemic_mean:.2f} & {row.acquisition_effect_mean:.2f} & "
                        f"{change} & {spread} " + r"\\")
        if endpoint != ENDPOINTS[-1]:
            rows.append(r"\addlinespace")
    table = r"""\begin{tabular}{@{}llrrrrrl@{}}
\toprule
Endpoint & Variant & Parameters & Random & Epistemic & $\Delta_{\rm acq}$ & Change & Seed range \\
\midrule
"""
    path.write_text(table + "\n".join(rows) + "\n" + r"\bottomrule" + "\n"
                    + r"\end{tabular}" + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_root", type=Path, default=Path("out_architecture_ablation"))
    parser.add_argument("--split_root", type=Path, default=Path("outputs_splits_similarity"))
    parser.add_argument("--out_dir", type=Path, default=Path("analysis/architecture_ablation"))
    args = parser.parse_args()

    curves = collect(args.run_root, args.split_root)
    effects, summary = summarize(curves)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    curves.to_csv(args.out_dir / "learning_curves.csv", index=False)
    effects.to_csv(args.out_dir / "per_seed_effects.csv")
    summary.to_csv(args.out_dir / "descriptive_summary.csv")
    write_effect_table(summary, args.out_dir / "architecture_effects_table.tex")
    plot_curves(curves, args.out_dir)
    print(f"Validated {len(curves)} round records and summarized {len(effects)} paired effects.")


if __name__ == "__main__":
    main()

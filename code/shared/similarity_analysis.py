#!/usr/bin/env python3
"""Paired learning-curve analysis for the random/scaffold/cluster study.

Primary summaries are final-round and rounds-1-to-10 mean RMSE. Each method is
compared with random acquisition on the same test set; split interactions pair
the resulting effects by seed. The seed, not the molecule, is the replicate.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from initialization_ablation_analysis import bh, exact_sign_flip_pvalue, seed_bootstrap
from shared_splits import parse_seeds, resolve_endpoint_specs

MODES = ("random", "scaffold", "cluster")
BACKENDS = ("mc_dropout", "deep_ensemble")
METHODS = ("random", "epistemic", "coreset")
SLUGS = {"KSOL": "ksol", "HLM CLint": "hlm_clint", "Caco-2 Permeability Efflux": "efflux"}


def prediction_path(root: Path, mode: str, backend: str, seed: int, endpoint: str,
                    method: str, round_idx: int) -> Path:
    return (root / mode / backend / f"seed{seed}" / SLUGS[endpoint] /
            "outputs_predictions" / mode / f"seed{seed}" / endpoint / method /
            f"round{round_idx}_test_predictions.csv")


def collect(root: Path, endpoints: list[str], seeds: list[int]) -> pd.DataFrame:
    rows = []
    for mode, backend, endpoint, seed in itertools.product(MODES, BACKENDS, endpoints, seeds):
        for round_idx in range(11):
            reference = None
            for method in METHODS:
                path = prediction_path(root, mode, backend, seed, endpoint, method, round_idx)
                if not path.is_file():
                    raise FileNotFoundError(path)
                frame = pd.read_csv(path).sort_values("test_idx").reset_index(drop=True)
                keys = frame[["test_idx", "smiles", "y_true"]]
                if reference is None:
                    reference = keys
                else:
                    pd.testing.assert_frame_equal(reference, keys, check_dtype=False)
                error = frame.y_pred.to_numpy(float) - frame.y_true.to_numpy(float)
                rows.extend([
                    {"split_mode": mode, "backend": backend, "endpoint": endpoint,
                     "seed": seed, "round": round_idx, "method": method,
                     "metric": "RMSE", "value": float(np.sqrt(np.mean(error ** 2)))},
                    {"split_mode": mode, "backend": backend, "endpoint": endpoint,
                     "seed": seed, "round": round_idx, "method": method,
                     "metric": "MAE", "value": float(np.mean(np.abs(error)))},
                ])
    return pd.DataFrame(rows)


def summarize_per_seed(curves: pd.DataFrame) -> pd.DataFrame:
    keys = ["split_mode", "backend", "endpoint", "seed", "method", "metric"]
    rows = []
    for key, group in curves.groupby(keys, sort=True):
        group = group.sort_values("round")
        if group["round"].tolist() != list(range(11)):
            raise ValueError(f"Missing or duplicate rounds for {key}")
        for summary, value in (
            ("final_round_10", group.iloc[-1].value),
            ("rounds_1_to_10_mean", group.loc[group["round"] >= 1, "value"].mean()),
        ):
            rows.append(dict(zip(keys, key), summary=summary, value=float(value)))
    return pd.DataFrame(rows)


def paired_effects(summaries: pd.DataFrame) -> pd.DataFrame:
    keys = ["split_mode", "backend", "endpoint", "seed", "metric", "summary"]
    wide = summaries.pivot(index=keys, columns="method", values="value").reset_index()
    rows = []
    for method in ("epistemic", "coreset"):
        part = wide[keys + ["random", method]].copy()
        part["compare_method"] = method
        part["al_minus_random"] = part[method] - part["random"]
        rows.append(part[keys + ["compare_method", "al_minus_random"]])
    return pd.concat(rows, ignore_index=True)


def infer_effects(effects: pd.DataFrame, n_boot: int, bootstrap_seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(bootstrap_seed)
    keys = ["backend", "endpoint", "compare_method", "metric", "summary"]
    rows = []
    for key, group in effects.groupby(["split_mode"] + keys, sort=True):
        group = group.sort_values("seed")
        d = group.al_minus_random.to_numpy(float)
        lo, hi = seed_bootstrap(d, rng, n_boot)
        rows.append(dict(zip(["split_mode"] + keys, key),
                         comparison="al_minus_random", n_seeds=len(d),
                         mean_difference=float(d.mean()), ci_low=lo, ci_high=hi,
                         raw_p_value=exact_sign_flip_pvalue(d)))
    wide = effects.pivot(index=keys + ["seed"], columns="split_mode", values="al_minus_random").reset_index()
    for mode_a, mode_b in itertools.combinations(MODES, 2):
        for key, group in wide.groupby(keys, sort=True):
            group = group.sort_values("seed")
            d = (group[mode_b] - group[mode_a]).to_numpy(float)
            lo, hi = seed_bootstrap(d, rng, n_boot)
            rows.append(dict(zip(keys, key), split_mode=f"{mode_b}_minus_{mode_a}",
                             comparison="difference_in_al_effect", n_seeds=len(d),
                             mean_difference=float(d.mean()), ci_low=lo, ci_high=hi,
                             raw_p_value=exact_sign_flip_pvalue(d)))
    result = pd.DataFrame(rows)
    result["hypothesis_family"] = (result.comparison + ":" + result.metric + ":" + result.summary)
    result["bh_q_value"] = np.nan
    for _, idx in result.groupby("hypothesis_family").groups.items():
        result.loc[idx, "bh_q_value"] = bh(result.loc[idx, "raw_p_value"])
    result["bh_significant"] = result.bh_q_value < 0.05
    return result


def plot_curves(curves: pd.DataFrame, out_dir: Path, endpoints: list[str]) -> None:
    colors = {"random": "#505050", "epistemic": "#2566a7", "coreset": "#c05a24"}
    labels = {"random": "Random", "epistemic": "Epistemic Top-k", "coreset": "Core-set"}
    for backend in BACKENDS:
        fig, axes = plt.subplots(len(endpoints), 3, figsize=(13, 3.2 * len(endpoints)), squeeze=False)
        for row, endpoint in enumerate(endpoints):
            for col, mode in enumerate(MODES):
                ax = axes[row, col]
                for method in METHODS:
                    data = curves.loc[
                        (curves.backend == backend) & (curves.endpoint == endpoint) &
                        (curves.split_mode == mode) & (curves.method == method) &
                        (curves.metric == "RMSE")
                    ]
                    grouped = data.groupby("round").value
                    x = np.arange(11)
                    mean = grouped.mean().reindex(x).to_numpy(float)
                    low = grouped.quantile(0.10).reindex(x).to_numpy(float)
                    high = grouped.quantile(0.90).reindex(x).to_numpy(float)
                    ax.plot(x, mean, label=labels[method], color=colors[method], linewidth=1.7)
                    ax.fill_between(x, low, high, color=colors[method], alpha=0.13)
                ax.set_title(f"{endpoint} | {mode}")
                ax.set_xlabel("Acquisition round")
                ax.set_ylabel("Test RMSE (original units)")
                ax.set_xticks(range(0, 11, 2))
                if (backend == "mc_dropout" and endpoint == "Caco-2 Permeability Efflux"
                        and mode == "random"):
                    # Keep the capped inverse-transform prediction visible in the
                    # main panel while showing the ordinary range in an inset.
                    inset = ax.inset_axes([0.10, 0.42, 0.58, 0.46])
                    for line in ax.lines:
                        detail_y = np.asarray(line.get_ydata(), dtype=float).copy()
                        detail_y[detail_y > 20] = np.nan
                        inset.plot(line.get_xdata(), detail_y,
                                   color=line.get_color(), linewidth=1.2)
                    inset.set_xlim(0, 10)
                    inset.set_ylim(5, 20)
                    inset.set_xticks([0, 5, 10])
                    inset.set_title("5--20 RMSE detail", fontsize=8)
                    inset.tick_params(labelsize=7)
                    ax.text(0.98, 0.98, "Round 6: one capped\nprediction at $10^6$",
                            transform=ax.transAxes, ha="right", va="top", fontsize=8)
        handles, names = axes[0, 0].get_legend_handles_labels()
        backend_label = {"mc_dropout": "MC Dropout", "deep_ensemble": "Deep Ensemble"}[backend]
        fig.suptitle(f"{backend_label}: seed mean and 10th–90th percentile", y=0.995)
        fig.legend(handles, names, loc="upper center", ncol=3, frameon=False,
                   bbox_to_anchor=(0.5, 0.962))
        fig.tight_layout(rect=(0, 0, 1, 0.925))
        fig.savefig(out_dir / f"learning_curves_{backend}.pdf", bbox_inches="tight")
        fig.savefig(out_dir / f"learning_curves_{backend}.png", dpi=180,
                    bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_root", default="out_similarity")
    parser.add_argument("--out_dir", default="analysis/similarity_study")
    parser.add_argument("--endpoints", default="KSOL,HLM CLint,Caco-2 Permeability Efflux")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--bootstrap_seed", type=int, default=20261202)
    args = parser.parse_args()
    endpoints = [spec.label for spec in resolve_endpoint_specs(args.endpoints)]
    seeds = parse_seeds(args.seeds)
    if len(seeds) != 10:
        parser.error("Inference requires the prespecified ten seeds")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    curves = collect(Path(args.run_root), endpoints, seeds)
    summaries = summarize_per_seed(curves)
    effects = paired_effects(summaries)
    inference = infer_effects(effects, args.n_boot, args.bootstrap_seed)
    curves.to_csv(out_dir / "per_seed_learning_curves.csv", index=False)
    summaries.to_csv(out_dir / "per_seed_summaries.csv", index=False)
    effects.to_csv(out_dir / "per_seed_al_effects.csv", index=False)
    inference.to_csv(out_dir / "paired_split_inference.csv", index=False)
    plot_curves(curves, out_dir, endpoints)
    (out_dir / "analysis_config.json").write_text(json.dumps({
        **vars(args), "bootstrap_unit": "seed", "formal_test": "exact paired sign-flip",
        "multiplicity": "BH within comparison:metric:summary family",
        "rounds_mean": "unweighted arithmetic mean of RMSE/MAE at rounds 1-10",
    }, indent=2) + "\n")
    print(f"[done] {len(curves)} curve rows; {len(inference)} tests; {out_dir}")


if __name__ == "__main__":
    main()

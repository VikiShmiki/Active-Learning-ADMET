#!/usr/bin/env python3
"""Paired seed-level analysis for the Task 9 initialization ablation.

Computes final-common-round RMSE/MAE effects for epistemic and core-set versus
random within each initialization regime, then paired differences of those AL
effects between regimes. Ten seeds are the experimental replicates; bootstrap
resampling (B=10,000 by default) controls Monte Carlo precision only.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ENDPOINTS = ["KSOL", "HLM CLint", "Caco-2 Permeability Efflux"]
SEEDS = list(range(10))
METHODS = ["random", "epistemic", "coreset"]
BACKENDS = ["mc_dropout", "deep_ensemble"]
REGIMES = ["target_stratified", "uniform_random", "ecfp_kcenter"]


def metrics(y_true, y_pred):
    error = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return {"RMSE": float(np.sqrt(np.mean(error ** 2))), "MAE": float(np.mean(np.abs(error)))}


def exact_sign_flip_pvalue(differences):
    d = np.asarray(differences, dtype=float)
    if not len(d):
        return float("nan")
    codes = np.arange(1 << len(d), dtype=np.uint64)[:, None]
    signs = 2.0 * (((codes >> np.arange(len(d), dtype=np.uint64)) & 1).astype(float)) - 1.0
    observed = abs(float(d.mean()))
    randomized = (signs * d).mean(axis=1)
    tolerance = np.finfo(float).eps * max(1.0, observed) * 16
    return float(np.mean(np.abs(randomized) >= observed - tolerance))


def seed_bootstrap(differences, rng, n_boot):
    d = np.asarray(differences, dtype=float)
    draws = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def bh(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p, kind="stable")
    adjusted = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(max=1.0)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def root_for(args, regime, backend, seed, endpoint):
    if regime == "target_stratified":
        return Path(args.target_mc_root if backend == "mc_dropout" else args.target_de_root)
    endpoint_slug = {
        "KSOL": "ksol",
        "HLM CLint": "hlm_clint",
        "Caco-2 Permeability Efflux": "efflux",
    }[endpoint]
    return Path(args.ablation_root) / regime / backend / f"seed{seed}" / endpoint_slug


def prediction_file(root, seed, endpoint, method, round_idx):
    return root / "outputs_predictions" / "cluster" / f"seed{seed}" / endpoint / method / f"round{round_idx}_test_predictions.csv"


def rounds(root, seed, endpoint, method):
    directory = root / "outputs_predictions" / "cluster" / f"seed{seed}" / endpoint / method
    values = []
    for path in directory.glob("round*_test_predictions.csv"):
        values.append(int(path.name.split("_", 1)[0].replace("round", "")))
    return sorted(values)


def collect_seed_metrics(args):
    rows = []
    for regime in REGIMES:
        for backend in BACKENDS:
            for endpoint in ENDPOINTS:
                for seed in SEEDS:
                    root = root_for(args, regime, backend, seed, endpoint)
                    method_rounds = {method: rounds(root, seed, endpoint, method) for method in METHODS}
                    if any(not value for value in method_rounds.values()):
                        raise FileNotFoundError(
                            f"Incomplete predictions regime={regime} backend={backend} "
                            f"endpoint={endpoint} seed={seed}: {method_rounds}"
                        )
                    common_round = min(max(value) for value in method_rounds.values())
                    if common_round != 10:
                        raise ValueError(
                            f"Expected round 10, got {common_round}: {regime}/{backend}/{endpoint}/seed{seed}"
                        )
                    reference = None
                    for method in METHODS:
                        frame = pd.read_csv(prediction_file(root, seed, endpoint, method, common_round))
                        keys = frame[["test_idx", "smiles", "y_true"]].sort_values("test_idx").reset_index(drop=True)
                        if reference is None:
                            reference = keys
                        else:
                            pd.testing.assert_frame_equal(reference, keys, check_dtype=False)
                        for metric, value in metrics(frame.y_true, frame.y_pred).items():
                            rows.append({
                                "regime": regime, "backend": backend, "endpoint": endpoint,
                                "seed": seed, "method": method, "round": common_round,
                                "metric": metric, "value": value,
                            })
    return pd.DataFrame(rows)


def add_effects(seed_metrics):
    index = ["regime", "backend", "endpoint", "seed", "round", "metric"]
    wide = seed_metrics.pivot(index=index, columns="method", values="value").reset_index()
    rows = []
    for method in ["epistemic", "coreset"]:
        part = wide[index + ["random", method]].copy()
        part["compare_method"] = method
        part["al_minus_random"] = part[method] - part["random"]
        rows.append(part[index + ["compare_method", "random", method, "al_minus_random"]].rename(columns={method: "al_value", "random": "random_value"}))
    return pd.concat(rows, ignore_index=True)


def aggregate_effects(effects, rng, n_boot):
    rows = []
    keys = ["regime", "backend", "endpoint", "compare_method", "metric"]
    for key, group in effects.groupby(keys, sort=True):
        group = group.sort_values("seed")
        d = group.al_minus_random.to_numpy(float)
        lo, hi = seed_bootstrap(d, rng, n_boot)
        rows.append(dict(zip(keys, key), comparison_type="al_minus_random",
                         n_seeds=len(d), n_boot=n_boot, mean_difference=float(d.mean()),
                         ci_low=lo, ci_high=hi, raw_p_value=exact_sign_flip_pvalue(d),
                         seed_ids=",".join(map(str, group.seed)),
                         seed_differences=json.dumps(d.tolist())))
    return pd.DataFrame(rows)


def regime_interactions(effects, rng, n_boot):
    rows = []
    index = ["backend", "endpoint", "seed", "compare_method", "metric"]
    wide = effects.pivot(index=index, columns="regime", values="al_minus_random").reset_index()
    for regime_a, regime_b in itertools.combinations(REGIMES, 2):
        for key, group in wide.groupby(["backend", "endpoint", "compare_method", "metric"], sort=True):
            group = group.sort_values("seed")
            d = (group[regime_b] - group[regime_a]).to_numpy(float)
            lo, hi = seed_bootstrap(d, rng, n_boot)
            rows.append({
                "comparison_type": "difference_in_al_effects",
                "regime": f"{regime_b}_minus_{regime_a}",
                "regime_a": regime_a, "regime_b": regime_b,
                "backend": key[0], "endpoint": key[1], "compare_method": key[2],
                "metric": key[3], "n_seeds": len(d), "n_boot": n_boot,
                "mean_difference": float(d.mean()), "ci_low": lo, "ci_high": hi,
                "raw_p_value": exact_sign_flip_pvalue(d),
                "seed_ids": ",".join(map(str, group.seed)),
                "seed_differences": json.dumps(d.tolist()),
            })
    return pd.DataFrame(rows)


def apply_multiplicity(frame):
    result = frame.copy()
    result["hypothesis_family"] = result.comparison_type + ":" + result.metric
    result["family_size"] = result.groupby("hypothesis_family").raw_p_value.transform("size")
    result["bh_q_value"] = np.nan
    for _, idx in result.groupby("hypothesis_family").groups.items():
        result.loc[idx, "bh_q_value"] = bh(result.loc[idx, "raw_p_value"])
    result["raw_significant"] = result.raw_p_value < 0.05
    result["bh_significant"] = result.bh_q_value < 0.05
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target_mc_root", default="out_mc_dropout_paper_ready")
    parser.add_argument("--target_de_root", default="out_ensemble_paper_ready")
    parser.add_argument("--ablation_root", default="out_initialization_ablation")
    parser.add_argument("--out_dir", default="analysis/initialization_ablation")
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--bootstrap_seed", type=int, default=20260815)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.bootstrap_seed)
    seed_metrics = collect_seed_metrics(args)
    effects = add_effects(seed_metrics)
    aggregate = aggregate_effects(effects, rng, args.n_boot)
    interactions = regime_interactions(effects, rng, args.n_boot)
    inference = apply_multiplicity(pd.concat([aggregate, interactions], ignore_index=True))
    seed_metrics.to_csv(out_dir / "seed_metrics.csv", index=False)
    effects.to_csv(out_dir / "al_minus_random_per_seed.csv", index=False)
    inference.to_csv(out_dir / "initialization_inference.csv", index=False)
    config = vars(args) | {
        "estimand": "mean paired seed-level metric difference",
        "formal_test": "exact two-sided paired sign-flip",
        "bootstrap_unit": "seed",
        "effective_replicates": 10,
    }
    (out_dir / "analysis_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"[done] seed_metrics={len(seed_metrics)} effects={len(effects)} inference={len(inference)} out={out_dir}")


if __name__ == "__main__":
    main()

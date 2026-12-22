#!/usr/bin/env python3
"""Relate size-matched training-pool chemistry to archived paired acquisition effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import DataStructs, rdBase
from scipy.stats import rankdata, spearmanr

from final_protocol import DEFAULT_SEEDS, DEFAULT_SPLIT_MODE, ENDPOINT_SPECS, FINAL_SPLIT_ROOT, MAIN_ACQ_METHODS
from make_initialization_ablation_splits import smiles_fingerprints

ENDPOINTS = tuple(spec.label for spec in ENDPOINT_SPECS if spec.label != "MGMB")
BACKENDS = ("mc_dropout", "deep_ensemble")
METHODS = tuple(method for method in MAIN_ACQ_METHODS if method != "random")
DIVERSITY_METHODS = ("badge", "coreset")
N_DRAWS = 10
N_NEIGHBORS = 5
RNG_SEED = 20261221
CHARACTERISTICS = ("mean_pairwise_distance", "median_fifth_neighbor_similarity",
                   "local_rank_gap_ratio")
OUTCOMES = ("all_methods_pct_rmse", "diversity_methods_pct_rmse")


def neighbor_statistics(similarity: np.ndarray, activity: np.ndarray) -> dict:
    """Summarize global spread and ranked target variation on local edges."""
    n = len(activity)
    ranks = rankdata(activity, method="average")
    rank_gaps = np.abs(ranks[:, None] - ranks)
    overall_gap = rank_gaps.sum() / (n * (n - 1))
    if overall_gap <= 0:
        raise ValueError("Local activity variation is undefined for a constant target")

    globally_dissimilar = 1.0 - np.mean(similarity[np.triu_indices(n, k=1)])
    np.fill_diagonal(similarity, -np.inf)
    # Stable ties resolve to the lower source index in the size-matched draw.
    neighbors = np.argsort(-similarity, axis=1, kind="stable")[:, :N_NEIGHBORS]
    anchor = np.arange(n)
    return {
        "mean_pairwise_distance": globally_dissimilar,
        "median_fifth_neighbor_similarity": np.median(similarity[anchor, neighbors[:, -1]]),
        "local_rank_gap_ratio": rank_gaps[anchor[:, None], neighbors].mean() / overall_gap,
    }


def summarize_pools(split_root: Path) -> tuple[pd.DataFrame, int]:
    pools = {}
    for endpoint in ENDPOINTS:
        for seed in DEFAULT_SEEDS:
            source = split_root / DEFAULT_SPLIT_MODE / f"seed{seed}" / endpoint / "train_pool.csv"
            pool = pd.read_csv(source, usecols=["source_idx", "smiles", "y_true"]).sort_values("source_idx")
            if pool.source_idx.duplicated().any() or pool.smiles.duplicated().any():
                raise ValueError(f"Duplicate molecules: {source}")
            if not np.isfinite(pool.y_true).all():
                raise ValueError(f"Nonfinite target values: {source}")
            pools[endpoint, seed] = pool
    sample_size = min(map(len, pools.values()))
    if sample_size <= N_NEIGHBORS:
        raise ValueError("Training pools are too small for the selected neighborhood")

    rows = []
    for endpoint_index, endpoint in enumerate(ENDPOINTS):
        smiles = sorted({smi for seed in DEFAULT_SEEDS for smi in pools[endpoint, seed].smiles})
        fingerprints = dict(zip(smiles, smiles_fingerprints(smiles)))
        for seed in DEFAULT_SEEDS:
            pool = pools[endpoint, seed]
            rng = np.random.default_rng([RNG_SEED, endpoint_index, seed])
            draws = []
            for _ in range(N_DRAWS if len(pool) > sample_size else 1):
                idx = np.sort(rng.choice(len(pool), size=sample_size, replace=False))
                sample = pool.iloc[idx]
                fps = [fingerprints[smi] for smi in sample.smiles]
                similarity = np.array([DataStructs.BulkTanimotoSimilarity(fp, fps) for fp in fps])
                draws.append(neighbor_statistics(similarity, sample.y_true.to_numpy(float)))
            rows.append({"endpoint": endpoint, "seed": seed, "train_pool_size": len(pool),
                         "n_draws": len(draws), **pd.DataFrame(draws).mean().to_dict()})
        print(f"[summarized] {endpoint}: {len(DEFAULT_SEEDS)} size-matched pools", flush=True)
    return pd.DataFrame(rows), sample_size


def load_acquisition_effects(source: Path) -> pd.DataFrame:
    paired = pd.read_csv(source)
    paired = paired.loc[
        (paired.comparison_type == "within") & (paired.baseline_method == "random")
        & (paired.round_label == "final") & (paired.metric == "RMSE")
    ].copy()
    keys = ["endpoint", "backend", "compare_method", "seed"]
    expected = pd.MultiIndex.from_product([ENDPOINTS, BACKENDS, METHODS, DEFAULT_SEEDS], names=keys)
    observed = pd.MultiIndex.from_frame(paired[keys])
    if observed.has_duplicates or set(observed) != set(expected):
        raise ValueError("Unexpected matched endpoint, backend, method, or seed coverage")
    np.testing.assert_allclose(paired.compare_value - paired.baseline_value, paired.observed_delta)
    if not paired.baseline_value.gt(0).all() or not np.isfinite(paired.observed_delta).all():
        raise ValueError("Invalid final paired RMSE values")
    np.testing.assert_array_equal(paired.baseline_labeled, paired.compare_labeled)
    round_nine = paired.endpoint.eq("MBPB") & paired.seed.isin([0, 5, 6])
    np.testing.assert_array_equal(paired["round"], np.where(round_nine, 9, 10))
    paired["pct_rmse"] = 100.0 * paired.observed_delta / paired.baseline_value
    return paired[keys + ["round", "baseline_labeled", "baseline_value", "compare_value", "pct_rmse"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-root", type=Path, default=Path(FINAL_SPLIT_ROOT))
    parser.add_argument("--paired", type=Path, default=Path(
        "analysis/final_paper_ready/paired_analysis/all_comparisons_per_seed.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/endpoint_characteristics"))
    args = parser.parse_args()

    paired = load_acquisition_effects(args.paired)
    per_seed, sample_size = summarize_pools(args.split_root)
    budget = paired.merge(per_seed[["endpoint", "seed", "train_pool_size"]],
                          on=["endpoint", "seed"], validate="many_to_one")
    np.testing.assert_array_equal(budget.baseline_labeled,
                                  np.minimum(budget.train_pool_size, 200 + 48 * budget["round"]))
    pool_summary = per_seed.groupby("endpoint")[["train_pool_size", *CHARACTERISTICS]].median()
    method_effects = paired.groupby(["endpoint", "backend", "compare_method"], as_index=False).pct_rmse.mean()
    endpoint_summary = pool_summary.assign(
        all_methods_pct_rmse=method_effects.groupby("endpoint").pct_rmse.mean(),
        diversity_methods_pct_rmse=method_effects.loc[
            method_effects.compare_method.isin(DIVERSITY_METHODS)].groupby("endpoint").pct_rmse.mean(),
    ).reindex(ENDPOINTS)

    associations = []
    for measure in CHARACTERISTICS:
        for outcome in OUTCOMES:
            x, y = endpoint_summary[measure], endpoint_summary[outcome]
            rho = spearmanr(x, y).statistic
            leave_one_out = [spearmanr(x.drop(item), y.drop(item)).statistic for item in x.index]
            associations.append(dict(characteristic=measure, outcome=outcome, n_endpoints=len(x),
                                     spearman_rho=rho, loo_min=min(leave_one_out),
                                     loo_max=max(leave_one_out)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.out_dir / "per_seed_pool_characteristics.csv", index=False)
    method_effects.to_csv(args.out_dir / "method_effects.csv", index=False)
    endpoint_summary.to_csv(args.out_dir / "endpoint_summary.csv")
    pd.DataFrame(associations).to_csv(args.out_dir / "descriptive_associations.csv", index=False)
    metadata = dict(split_root=str(args.split_root), paired_source=str(args.paired),
                    sample_size=sample_size, subsamples_per_split=N_DRAWS,
                    neighbors=N_NEIGHBORS, rng_seed=RNG_SEED, rdkit_version=rdBase.rdkitVersion,
                    size_matching="minimum of the 80 locked training pools",
                    endpoint_pool_summary="median over seeds after averaging each seed's draws",
                    activity_base="mean absolute difference in midranks over all distinct pairs",
                    effect="100 * (acquisition RMSE - matched random RMSE) / matched random RMSE")
    (args.out_dir / "analysis_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[complete] {len(per_seed)} training pools, {len(paired)} paired effects")


if __name__ == "__main__":
    main()

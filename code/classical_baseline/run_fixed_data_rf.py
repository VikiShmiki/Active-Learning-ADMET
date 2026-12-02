#!/usr/bin/env python3
"""Fixed-data ECFP4 + RDKit-descriptor Random Forest baseline.

The baseline is fitted once for each endpoint/seed on the exact labeled set of
the existing random-acquisition trajectory at its final available prediction
round (round 10 except the three documented MBPB trajectories ending at round
9). Hyperparameters are prespecified; no test data are used for preprocessing,
model selection, or fitting.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer


PAPER_ENDPOINTS = [
    "LogD", "KSOL", "HLM CLint", "MLM CLint", "Caco-2 Papp A->B",
    "Caco-2 Permeability Efflux", "MPPB", "MBPB",
]
DEFAULT_SEEDS = list(range(10))
FP_BITS = 2048
FP_RADIUS = 2
RD_DESC_FUNCS = [
    Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA,
    Descriptors.NumHAcceptors, Descriptors.NumHDonors,
    Descriptors.HeavyAtomCount, Descriptors.NumRotatableBonds,
    Descriptors.FractionCSP3, Descriptors.RingCount,
]
RF_PARAMS = {
    "n_estimators": 500,
    "max_features": "sqrt",
    "min_samples_leaf": 1,
    "bootstrap": True,
    "criterion": "squared_error",
}


def parse_csv(value: str, cast=str):
    return [cast(x.strip()) for x in value.split(",") if x.strip()]


def metric_values(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    error = y_pred - y_true
    return {
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "MAE": float(np.mean(np.abs(error))),
    }


def molecule_features(smiles: str, generator) -> np.ndarray:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smiles!r}")
    fp = generator.GetFingerprintAsNumPy(mol).astype(np.float32, copy=False)
    desc = np.asarray([func(mol) for func in RD_DESC_FUNCS], dtype=np.float32)
    desc[~np.isfinite(desc)] = np.nan
    return np.concatenate([fp, desc])


def feature_matrix(smiles, cache: dict[str, np.ndarray], generator) -> np.ndarray:
    rows = []
    for smi in smiles:
        key = str(smi)
        if key not in cache:
            cache[key] = molecule_features(key, generator)
        rows.append(cache[key])
    return np.stack(rows).astype(np.float32, copy=False)


def prediction_rounds(pred_dir: Path) -> list[int]:
    rounds = []
    for path in pred_dir.glob("round*_test_predictions.csv"):
        try:
            rounds.append(int(path.name.split("_", 1)[0].replace("round", "")))
        except ValueError:
            pass
    return sorted(rounds)


def reconstruct_labeled_set(
    train_pool: pd.DataFrame,
    acquisition_dir: Path,
    final_round: int,
) -> tuple[pd.DataFrame, list[Path]]:
    """Reconstruct the exact random-trajectory set used by a final model."""

    selected = set(
        train_pool.loc[train_pool["initial_labeled"].astype(int) == 1, "train_pool_idx"]
        .astype(int).tolist()
    )
    paths = []
    for round_idx in range(1, final_round + 1):
        path = acquisition_dir / f"round{round_idx}_selected.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing acquisition artifact: {path}")
        acquired = pd.read_csv(path)
        if "pool_idx" not in acquired:
            raise KeyError(f"pool_idx missing from {path}")
        pool_idx = acquired["pool_idx"].astype(int).tolist()
        if selected.intersection(pool_idx):
            raise ValueError(f"Duplicate acquisition before/at round {round_idx}: {path}")
        selected.update(pool_idx)
        paths.append(path)
    labeled = train_pool[train_pool["train_pool_idx"].astype(int).isin(selected)].copy()
    if len(labeled) != len(selected):
        raise ValueError("Trajectory indices did not map one-to-one into train_pool.csv")
    return labeled.sort_values("train_pool_idx").reset_index(drop=True), paths


def exact_sign_flip_pvalue(differences) -> float:
    d = np.asarray(differences, dtype=np.float64)
    d = d[np.isfinite(d)]
    if not len(d):
        return float("nan")
    codes = np.arange(1 << len(d), dtype=np.uint64)[:, None]
    signs = 2.0 * (((codes >> np.arange(len(d), dtype=np.uint64)) & 1).astype(float)) - 1.0
    observed = abs(float(d.mean()))
    randomized = (signs * d).mean(axis=1)
    tol = np.finfo(float).eps * max(1.0, observed) * 16
    return float(np.mean(np.abs(randomized) >= observed - tol))


def seed_bootstrap(differences, rng, n_boot=10000, alpha=0.05):
    d = np.asarray(differences, dtype=np.float64)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    draws = d[idx].mean(axis=1)
    return float(np.quantile(draws, alpha / 2)), float(np.quantile(draws, 1 - alpha / 2))


def run_one(args, endpoint: str, seed: int, cache: dict[str, np.ndarray], generator):
    split_dir = Path(args.split_root) / args.split_mode / f"seed{seed}" / endpoint
    acq_dir = (
        Path(args.trajectory_root) / "outputs_acquisition" / args.split_mode
        / f"seed{seed}" / endpoint / "random"
    )
    mc_pred_dir = (
        Path(args.mc_root) / "outputs_predictions" / args.split_mode
        / f"seed{seed}" / endpoint / "random"
    )
    rounds = prediction_rounds(mc_pred_dir)
    if not rounds:
        raise FileNotFoundError(f"No GNN random prediction rounds in {mc_pred_dir}")
    final_round = max(rounds)
    if final_round != 10 and not (endpoint == "MBPB" and seed in {0, 5, 6} and final_round == 9):
        raise ValueError(f"Unexpected final round {final_round} for seed={seed}, endpoint={endpoint}")

    train_pool = pd.read_csv(split_dir / "train_pool.csv")
    validation = pd.read_csv(split_dir / "validation.csv")
    test = pd.read_csv(split_dir / "test.csv")
    labeled, acq_paths = reconstruct_labeled_set(train_pool, acq_dir, final_round)

    mc_path = mc_pred_dir / f"round{final_round}_test_predictions.csv"
    mc_pred = pd.read_csv(mc_path)
    expected_labeled = int(mc_pred["labeled"].iloc[0])
    if len(labeled) != expected_labeled:
        raise ValueError(
            f"Labeled count mismatch for {endpoint}/seed{seed}: "
            f"reconstructed={len(labeled)}, GNN={expected_labeled}"
        )
    aligned = test[["test_idx", "smiles", "y_true"]].merge(
        mc_pred[["test_idx", "smiles", "y_true"]],
        on=["test_idx", "smiles"], suffixes=("_split", "_gnn"), validate="one_to_one",
    )
    if len(aligned) != len(test) or not np.allclose(aligned.y_true_split, aligned.y_true_gnn):
        raise ValueError(f"Test alignment mismatch for {endpoint}/seed{seed}")

    x_train = feature_matrix(labeled.smiles, cache, generator)
    x_val = feature_matrix(validation.smiles, cache, generator)
    x_test = feature_matrix(test.smiles, cache, generator)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_train = imputer.fit_transform(x_train)  # preprocessing fit only on labeled data
    x_val = imputer.transform(x_val)
    x_test = imputer.transform(x_test)

    model = RandomForestRegressor(
        **RF_PARAMS, random_state=int(seed), n_jobs=int(args.n_jobs),
    )
    model.fit(x_train, labeled.y_true.to_numpy(dtype=float))
    val_pred = model.predict(x_val)  # diagnostic only; no tuning/model selection
    test_pred = model.predict(x_test)
    val_metrics = metric_values(validation.y_true, val_pred)
    test_metrics = metric_values(test.y_true, test_pred)

    out_run = Path(args.out_root) / args.split_mode / f"seed{seed}" / endpoint
    out_run.mkdir(parents=True, exist_ok=True)
    predictions = test[["test_idx", "source_idx", "smiles", "y_true", "cluster_id"]].copy()
    predictions["seed"] = seed
    predictions["endpoint"] = endpoint
    predictions["model"] = "rf_ecfp4_rdkit"
    predictions["round"] = final_round
    predictions["labeled"] = len(labeled)
    predictions["y_pred"] = test_pred
    predictions["abs_error"] = np.abs(predictions.y_pred - predictions.y_true)
    predictions["sq_error"] = (predictions.y_pred - predictions.y_true) ** 2
    predictions.to_csv(out_run / "test_predictions.csv", index=False)

    metadata = {
        "model": "RandomForestRegressor",
        "feature_set": "ECFP4_2048_radius2_chiral_plus_9_RDKit_descriptors",
        "rf_params": {**RF_PARAMS, "random_state": seed},
        "preprocessing": "median imputation fit on labeled training data only",
        "hyperparameter_selection": "none_prespecified; validation metrics diagnostic only",
        "seed": seed,
        "endpoint": endpoint,
        "split_mode": args.split_mode,
        "trajectory_method": "random",
        "actual_round": final_round,
        "labeled_size": len(labeled),
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "split_dir": str(split_dir.resolve()),
        "acquisition_artifacts": [str(p.resolve()) for p in acq_paths],
        "gnn_reference_prediction": str(mc_path.resolve()),
        "test_used_for_selection_or_fitting": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_run / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return {
        "seed": seed, "endpoint": endpoint, "actual_round": final_round,
        "labeled": len(labeled), "rf_val_rmse": val_metrics["RMSE"],
        "rf_val_mae": val_metrics["MAE"], "rf_test_rmse": test_metrics["RMSE"],
        "rf_test_mae": test_metrics["MAE"],
    }, predictions


def add_gnn_comparisons(summary: pd.DataFrame, args) -> pd.DataFrame:
    rows = []
    for _, rf in summary.iterrows():
        for backend, root in [("mc_dropout", args.mc_root), ("deep_ensemble", args.de_root)]:
            path = (
                Path(root) / "outputs_predictions" / args.split_mode
                / f"seed{int(rf.seed)}" / rf.endpoint / "random"
                / f"round{int(rf.actual_round)}_test_predictions.csv"
            )
            gnn = pd.read_csv(path)
            if int(gnn["labeled"].iloc[0]) != int(rf.labeled):
                raise ValueError(f"GNN labeled-budget mismatch in {path}")
            rf_pred_path = (
                Path(args.out_root) / args.split_mode / f"seed{int(rf.seed)}"
                / rf.endpoint / "test_predictions.csv"
            )
            rf_pred = pd.read_csv(rf_pred_path)
            aligned = rf_pred[["test_idx", "smiles", "y_true"]].merge(
                gnn[["test_idx", "smiles", "y_true"]],
                on=["test_idx", "smiles"], suffixes=("_rf", "_gnn"),
                validate="one_to_one",
            )
            if len(aligned) != len(rf_pred) or not np.allclose(aligned.y_true_rf, aligned.y_true_gnn):
                raise ValueError(f"RF/GNN test alignment mismatch in {path}")
            gm = metric_values(gnn.y_true, gnn.y_pred)
            for metric, rf_col in [("RMSE", "rf_test_rmse"), ("MAE", "rf_test_mae")]:
                rf_value = float(rf[rf_col])
                rows.append({
                    "seed": int(rf.seed), "endpoint": rf.endpoint,
                    "actual_round": int(rf.actual_round), "labeled": int(rf.labeled),
                    "gnn_backend": backend, "metric": metric,
                    "rf_value": rf_value, "gnn_value": gm[metric],
                    "delta_rf_minus_gnn": rf_value - gm[metric],
                })
    return pd.DataFrame(rows)


def benjamini_hochberg(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    adjusted = ranked * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(max=1.0)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def aggregate_comparisons(comparisons: pd.DataFrame, bootstrap_seed: int) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(bootstrap_seed)
    for (backend, metric), group in comparisons.groupby(["gnn_backend", "metric"], sort=True):
        # Endpoint means keep each endpoint equally weighted; inference resamples the 10 paired seeds
        # within endpoint, matching the benchmark's experimental replicate definition.
        for endpoint, sub in group.groupby("endpoint", sort=True):
            d = sub.sort_values("seed").delta_rf_minus_gnn.to_numpy(float)
            lo, hi = seed_bootstrap(d, rng)
            rows.append({
                "comparison": "rf_minus_gnn_random_trajectory",
                "gnn_backend": backend, "endpoint": endpoint, "metric": metric,
                "n_seeds": len(d), "mean_delta_rf_minus_gnn": float(d.mean()),
                "ci_low": lo, "ci_high": hi,
                "exact_sign_flip_pvalue": exact_sign_flip_pvalue(d),
                "rf_better_seed_count": int(np.sum(d < 0)),
                "gnn_better_seed_count": int(np.sum(d > 0)),
                "actual_round_min": int(sub.actual_round.min()),
                "actual_round_max": int(sub.actual_round.max()),
            })
    result = pd.DataFrame(rows)
    result["hypothesis_family"] = "rf_vs_gnn_random_trajectory:" + result["metric"]
    result["family_size"] = result.groupby("hypothesis_family")[
        "exact_sign_flip_pvalue"
    ].transform("size")
    result["bh_q_value"] = np.nan
    for _, idx in result.groupby("hypothesis_family").groups.items():
        result.loc[idx, "bh_q_value"] = benjamini_hochberg(
            result.loc[idx, "exact_sign_flip_pvalue"].to_numpy(float)
        )
    result["raw_significant"] = result["exact_sign_flip_pvalue"] < 0.05
    result["bh_significant"] = result["bh_q_value"] < 0.05
    return result


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split_root", default="outputs_splits_final")
    p.add_argument("--trajectory_root", default="out_mc_dropout_paper_ready")
    p.add_argument("--mc_root", default="out_mc_dropout_paper_ready")
    p.add_argument("--de_root", default="out_ensemble_paper_ready")
    p.add_argument("--out_root", default="out_classical_rf_fixed_data")
    p.add_argument("--split_mode", default="cluster")
    p.add_argument("--endpoints", default=",".join(PAPER_ENDPOINTS))
    p.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    p.add_argument("--n_jobs", type=int, default=4)
    p.add_argument("--bootstrap_seed", type=int, default=20260814)
    return p.parse_args()


def main():
    args = parse_args()
    endpoints = parse_csv(args.endpoints)
    seeds = parse_csv(args.seeds, int)
    Path(args.out_root).mkdir(parents=True, exist_ok=True)
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS, fpSize=FP_BITS, includeChirality=True,
    )
    all_rows = []
    cache = {}
    for endpoint in endpoints:
        for seed in seeds:
            print(f"[rf] endpoint={endpoint} seed={seed}", flush=True)
            row, _ = run_one(args, endpoint, seed, cache, generator)
            all_rows.append(row)
    summary = pd.DataFrame(all_rows).sort_values(["endpoint", "seed"])
    summary.to_csv(Path(args.out_root) / "rf_metrics_by_endpoint_seed.csv", index=False)
    comparisons = add_gnn_comparisons(summary, args)
    comparisons.to_csv(Path(args.out_root) / "rf_vs_gnn_paired.csv", index=False)
    aggregate = aggregate_comparisons(comparisons, args.bootstrap_seed)
    aggregate.to_csv(Path(args.out_root) / "rf_vs_gnn_endpoint_summary.csv", index=False)
    config = {
        "endpoints": endpoints, "seeds": seeds, "rf_params": RF_PARAMS,
        "n_jobs": args.n_jobs, "bootstrap_seed": args.bootstrap_seed,
        "note": "Predictor-competitiveness check, not uncertainty-backend comparison.",
    }
    (Path(args.out_root) / "run_config.json").write_text(json.dumps(config, indent=2))
    print(f"[done] fits={len(summary)} out={args.out_root}", flush=True)


if __name__ == "__main__":
    main()

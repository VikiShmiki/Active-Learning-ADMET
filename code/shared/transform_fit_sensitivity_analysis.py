#!/usr/bin/env python3
"""Prespecified paired analysis of the targeted transform-fit experiment."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from initialization_ablation_analysis import bh, exact_sign_flip_pvalue, seed_bootstrap
from joint_validator import validate_joint
from schema_validator import validate_out_root

ARMS = ("legacy_pool_fit", "target_stratified_initial_fit", "uniform_initial_fit")
BACKENDS = ("mc_dropout", "deep_ensemble")
ENDPOINTS = ("HLM CLint", "Caco-2 Permeability Efflux")
SLUGS = {"HLM CLint": "hlm_clint", "Caco-2 Permeability Efflux": "efflux"}
METHODS = ("random", "epistemic", "coreset")
CONTRASTS = (
    ("initial_fit_minus_legacy", "target_stratified_initial_fit", "legacy_pool_fit"),
    ("uniform_minus_initial_fit", "uniform_initial_fit", "target_stratified_initial_fit"),
    ("uniform_minus_legacy", "uniform_initial_fit", "legacy_pool_fit"),
)


def cell_root(repo: Path, arm: str, backend: str, seed: int, endpoint: str) -> Path:
    if arm == "legacy_pool_fit":
        return repo / ("out_mc_dropout_paper_ready" if backend == "mc_dropout"
                       else "out_ensemble_paper_ready")
    if arm == "target_stratified_initial_fit":
        return (repo / "out_transform_fit_sensitivity" / arm / backend /
                f"seed{seed}" / SLUGS[endpoint])
    if arm == "uniform_initial_fit":
        return (repo / "out_similarity" / "cluster" / backend /
                f"seed{seed}" / SLUGS[endpoint])
    raise ValueError(arm)


def prediction_path(repo: Path, arm: str, backend: str, seed: int,
                    endpoint: str, method: str, round_idx: int) -> Path:
    return (cell_root(repo, arm, backend, seed, endpoint) /
            "outputs_predictions" / "cluster" / f"seed{seed}" /
            endpoint / method / f"round{round_idx}_test_predictions.csv")


def validate_new_runs(repo: Path) -> None:
    errors = []
    for seed, endpoint in itertools.product(range(10), ENDPOINTS):
        locked = pd.read_csv(repo / "outputs_splits_final" / "cluster" /
                             f"seed{seed}" / endpoint / "initial_labeled.csv")
        locked = locked.sort_values("initial_order")[["smiles", "y_true"]].reset_index(drop=True)
        roots = {backend: cell_root(repo, "target_stratified_initial_fit", backend,
                                    seed, endpoint) for backend in BACKENDS}
        for backend, root in roots.items():
            errors.extend(validate_out_root(root))
            for method in METHODS:
                initial = (root / "outputs_acquisition" / "cluster" / f"seed{seed}" /
                           endpoint / method / "round0_initial_labeled.csv")
                observed = pd.read_csv(initial).sort_values("selection_rank")[
                    ["smiles", "y_true"]].reset_index(drop=True)
                pd.testing.assert_frame_equal(locked, observed, check_dtype=False)
                for round_idx in range(11):
                    meta = (root / "metadata" / "cluster" / f"seed{seed}" / endpoint /
                            method / f"round{round_idx}_run_meta.json")
                    if json.loads(meta.read_text()).get("transform_fit_scope") != "initial_labeled":
                        errors.append(f"Transform fit scope mismatch: {meta}")
        errors.extend(validate_joint(roots["mc_dropout"], roots["deep_ensemble"],
                                     "mc_dropout", "deep_ensemble", max_round=10))
    if errors:
        raise ValueError("New-run validation failed:\n" + "\n".join(errors[:30]))


def collect(repo: Path, arms: tuple[str, ...] = ARMS) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, audits = [], []
    for seed, endpoint, round_idx in itertools.product(range(10), ENDPOINTS, range(11)):
        reference = None
        for backend, arm, method in itertools.product(BACKENDS, arms, METHODS):
            path = prediction_path(repo, arm, backend, seed, endpoint, method, round_idx)
            frame = pd.read_csv(path).sort_values("test_idx").reset_index(drop=True)
            keys = frame[["test_idx", "smiles", "y_true"]]
            if reference is None:
                reference = keys
            else:
                pd.testing.assert_frame_equal(reference, keys, check_dtype=False)
            y_pred = frame.y_pred.to_numpy(float)
            y_true = frame.y_true.to_numpy(float)
            if not np.isfinite(y_pred).all() or not np.isfinite(y_true).all():
                raise ValueError(f"Nonfinite prediction or label: {path}")
            error = y_pred - y_true
            key = {"arm": arm, "backend": backend, "endpoint": endpoint,
                   "seed": seed, "round": round_idx, "method": method}
            rows.extend((dict(key, metric="RMSE", value=float(np.sqrt(np.mean(error ** 2)))),
                         dict(key, metric="MAE", value=float(np.mean(np.abs(error))))))
            audits.append(dict(key, max_abs_prediction=float(np.max(np.abs(y_pred))),
                               n_predictions_at_cap=int(np.sum(np.abs(y_pred) >= 1e6))))
    return pd.DataFrame(rows), pd.DataFrame(audits)


def summaries_and_effects(curves: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["arm", "backend", "endpoint", "seed", "method", "metric"]
    summaries = []
    for key, group in curves.groupby(keys, sort=True):
        group = group.sort_values("round")
        if group["round"].tolist() != list(range(11)):
            raise ValueError(f"Incomplete rounds: {key}")
        summaries.extend((dict(zip(keys, key), summary="rounds_1_to_10_mean",
                               value=float(group.loc[group["round"] >= 1, "value"].mean())),
                          dict(zip(keys, key), summary="final_round_10",
                               value=float(group.iloc[-1].value))))
    summary_frame = pd.DataFrame(summaries)
    effect_keys = ["arm", "backend", "endpoint", "seed", "metric", "summary"]
    wide = summary_frame.pivot(index=effect_keys, columns="method", values="value").reset_index()
    effects = []
    for method in ("epistemic", "coreset"):
        part = wide[effect_keys].copy()
        part["compare_method"] = method
        part["al_minus_random"] = wide[method] - wide["random"]
        effects.append(part)
    return summary_frame, pd.concat(effects, ignore_index=True)


def paired_contrasts(effects: pd.DataFrame) -> pd.DataFrame:
    keys = ["backend", "endpoint", "seed", "metric", "summary", "compare_method"]
    wide = effects.pivot(index=keys, columns="arm", values="al_minus_random").reset_index()
    rows = []
    for name, arm_a, arm_b in CONTRASTS:
        part = wide[keys].copy()
        part["contrast"] = name
        part["difference_in_al_effect"] = wide[arm_a] - wide[arm_b]
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def infer(contrasts: pd.DataFrame, n_boot: int, bootstrap_seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(bootstrap_seed)
    keys = ["backend", "endpoint", "compare_method", "metric", "summary", "contrast"]
    rows = []
    for key, group in contrasts.groupby(keys, sort=True):
        group = group.sort_values("seed")
        if group.seed.tolist() != list(range(10)):
            raise ValueError(f"Expected seeds 0--9: {key}")
        d = group.difference_in_al_effect.to_numpy(float)
        lo, hi = seed_bootstrap(d, rng, n_boot)
        rows.append(dict(zip(keys, key), n_seeds=10, mean_difference=float(d.mean()),
                         ci_low=lo, ci_high=hi,
                         raw_p_value=exact_sign_flip_pvalue(d)))
    frame = pd.DataFrame(rows)
    frame["family"] = (frame.metric + ":" + frame.summary + ":" +
                       np.where(frame.contrast == "uniform_minus_legacy",
                                "total_workflow", "primary_pairwise"))
    frame["bh_q_value"] = np.nan
    for _, idx in frame.groupby("family").groups.items():
        frame.loc[idx, "bh_q_value"] = bh(frame.loc[idx, "raw_p_value"])
    frame["bh_significant"] = frame.bh_q_value < 0.05
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out_dir", type=Path,
                        default=Path("analysis/transform_fit_sensitivity"))
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--bootstrap_seed", type=int, default=20261217)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    validate_new_runs(args.repo)
    curves, audit = collect(args.repo)
    summaries, effects = summaries_and_effects(curves)
    contrasts = paired_contrasts(effects)
    inference = infer(contrasts, args.n_boot, args.bootstrap_seed)
    for name, frame in (("learning_curves.csv", curves), ("prediction_cap_audit.csv", audit),
                        ("per_seed_summaries.csv", summaries),
                        ("per_seed_al_effects.csv", effects),
                        ("per_seed_contrasts.csv", contrasts),
                        ("paired_inference.csv", inference)):
        frame.to_csv(args.out_dir / name, index=False)
    (args.out_dir / "analysis_config.json").write_text(json.dumps({
        "arms": ARMS, "backends": BACKENDS, "endpoints": ENDPOINTS,
        "methods": METHODS, "contrasts": CONTRASTS, "primary_metric": "RMSE",
        "primary_summary": "rounds_1_to_10_mean", "n_seeds": 10,
        "n_boot": args.n_boot, "bootstrap_seed": args.bootstrap_seed,
        "formal_test": "exact paired seed sign-flip",
        "multiplicity": "BH within metric:summary:primary_pairwise family",
    }, indent=2) + "\n")
    print(f"[done] {len(curves)} curves, {len(inference)} tests; {args.out_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Validate the prospective grid and compare matched final-RMSE effects."""

from __future__ import annotations

import argparse
import itertools
import json
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

from efflux_inverse import fit_inverse, forward, inverse
from final_protocol import DEFAULT_ACQ_SIZE, DEFAULT_INITIAL_SIZE, DEFAULT_SEEDS, ENDPOINT_SPECS, MAIN_ACQ_METHODS
from initialization_ablation_analysis import bh, exact_sign_flip_pvalue, prediction_file, seed_bootstrap
from joint_validator import validate_joint
from schema_validator import validate_out_root

ENDPOINTS = tuple(spec.label for spec in ENDPOINT_SPECS if spec.label != "MGMB")
BACKENDS = ("mc_dropout", "deep_ensemble")
EFFLUX = "Caco-2 Permeability Efflux"
KEYS = ["backend", "endpoint", "seed", "round", "labeled", "compare_method"]
PREDICTION_KEYS = ["test_idx", "smiles", "y_true"]


def split_path(root, seed, endpoint):
    return root / "cluster" / f"seed{seed}" / endpoint


def expected_round(split, max_round):
    record = json.loads((split / "split_meta.json").read_text())
    if record.get("initialization_uses_target_labels") is not False:
        raise ValueError(f"Expected a uniform start: {split}")
    return min(max_round, ceil((record["train_pool_size"] - DEFAULT_INITIAL_SIZE) /
                               DEFAULT_ACQ_SIZE))


def validate_cell(cell, split, seed, endpoint, backend, max_round):
    last = expected_round(split, max_round)
    errors = validate_out_root(cell)
    if errors:
        raise ValueError("\n".join(errors[:10]))
    for method in MAIN_ACQ_METHODS:
        directory = cell / "metadata" / "cluster" / f"seed{seed}" / endpoint / method
        expected = {f"round{r}_run_meta.json" for r in range(last + 1)}
        if {p.name for p in directory.glob("round*_run_meta.json")} != expected:
            raise ValueError(f"Unexpected metadata rounds: {directory}")
        for r in range(last + 1):
            path = prediction_file(cell, seed, endpoint, method, r)
            record = json.loads((directory / f"round{r}_run_meta.json").read_text())
            fit = record.get("prospective_target_fit", {})
            if (not path.is_file() or record.get("transform_fit_scope") != "initial_labeled"
                    or fit.get("fit_label_count") != DEFAULT_INITIAL_SIZE
                    or ("efflux_point_inverse" in fit) != (endpoint == EFFLUX)
                    or record.get("seed") != seed or record.get("backend") != backend
                    or record.get("endpoint") != endpoint or record.get("method") != method):
                raise ValueError(f"Incomplete or mismatched prospective cell: {path}")
            if Path(record["initial_labeled_artifact_path"]).resolve() != (split / "initial_labeled.csv").resolve():
                raise ValueError(f"Wrong initial split: {path}")
    (cell / "validated.json").write_text(json.dumps(dict(
        backend=backend, seed=seed, endpoint=endpoint, final_round=last,
        methods=list(MAIN_ACQ_METHODS)), indent=2) + "\n")
    print(f"[validated] {backend} {endpoint} seed={seed} final={last}", flush=True)


def rmse(pred, y):
    error = np.asarray(pred, float) - np.asarray(y, float)
    return float(np.sqrt(np.mean(error * error)))


def locked_effects(path):
    frame = pd.read_csv(path)
    frame = frame.loc[(frame.comparison_type == "within") & (frame.metric == "RMSE")
                      & (frame.round_label == "final") & (frame.baseline_method == "random")]
    np.testing.assert_array_equal(frame.baseline_labeled, frame.compare_labeled)
    frame = frame.rename(columns={"baseline_labeled": "labeled",
                                  "observed_delta": "locked_published_effect"})
    return frame[KEYS + ["locked_published_effect"]]


def collect(args):
    rows = []
    locked = locked_effects(args.locked_paired)
    for endpoint, seed in itertools.product(ENDPOINTS, DEFAULT_SEEDS):
        split = split_path(args.split_root, seed, endpoint)
        source = split_path(args.locked_split_root, seed, endpoint)
        last = expected_round(split, 10)
        test = pd.read_csv(source / "test.csv")[PREDICTION_KEYS].sort_values("test_idx").reset_index(drop=True)
        y = test.y_true.to_numpy()
        cells = [args.run_root / backend / f"seed{seed}" / endpoint for backend in BACKENDS]
        for cell, backend in zip(cells, BACKENDS):
            manifest = json.loads((cell / "validated.json").read_text())
            if manifest != dict(backend=backend, endpoint=endpoint, seed=seed,
                                final_round=last, methods=list(MAIN_ACQ_METHODS)):
                raise ValueError(f"Invalid cell manifest: {cell}")
        errors = validate_joint(*cells, *BACKENDS, check_columns=False, max_round=last)
        if errors:
            raise ValueError("\n".join(errors[:10]))

        if endpoint == EFFLUX:
            labels = [pd.read_csv(source / f"{name}.csv").y_true.to_numpy()
                      for name in ("initial_labeled", "validation", "train_pool")]
            fit = fit_inverse(labels[0], labels[1], fit_labels=labels[2])

        for backend, cell, locked_root in zip(BACKENDS, cells, (args.locked_mc, args.locked_ens)):
            scores = {}
            locked_efflux = {}
            budget = min(DEFAULT_INITIAL_SIZE + last * DEFAULT_ACQ_SIZE,
                         json.loads((split / "split_meta.json").read_text())["train_pool_size"])
            for method in MAIN_ACQ_METHODS:
                frame = pd.read_csv(prediction_file(cell, seed, endpoint, method, last))
                frame = frame.sort_values("test_idx").reset_index(drop=True)
                pd.testing.assert_frame_equal(frame[PREDICTION_KEYS], test, check_dtype=False)
                if not frame.labeled.eq(budget).all() or not np.isfinite(frame.y_pred).all():
                    raise ValueError(f"Invalid final evaluation: {cell} {method}")
                scores[method] = rmse(frame.y_pred, y)
                if endpoint == EFFLUX:
                    old = pd.read_csv(prediction_file(locked_root, seed, endpoint, method, last))
                    old = old.sort_values("test_idx").reset_index(drop=True)
                    pd.testing.assert_frame_equal(old[PREDICTION_KEYS], test, check_dtype=False)
                    np.testing.assert_allclose(old.y_true_t, forward(y, fit), atol=1e-8)
                    locked_efflux[method] = rmse(inverse(old.pred_mean_t.to_numpy(), fit), y)
            for method in MAIN_ACQ_METHODS[1:]:
                rows.append(dict(backend=backend, endpoint=endpoint, seed=seed,
                                 round=last, labeled=budget, compare_method=method,
                                 prospective_random_rmse=scores["random"],
                                 prospective_policy_rmse=scores[method],
                                 prospective_effect=scores[method]-scores["random"],
                                 locked_efflux_effect=(locked_efflux[method]-locked_efflux["random"]
                                                       if endpoint == EFFLUX else np.nan)))
        print(f"[paired] {endpoint} seed={seed} round={last}", flush=True)
    result = pd.DataFrame(rows).merge(locked, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not result["_merge"].eq("both").all():
        raise ValueError("Prospective and locked comparisons have inconsistent coverage/budgets")
    result["locked_effect"] = result.locked_efflux_effect.fillna(result.locked_published_effect)
    result["effect_change"] = result.prospective_effect - result.locked_effect
    return result.drop(columns=["_merge", "locked_efflux_effect"])


def summarize(pairs):
    rng = np.random.default_rng(12345)
    rows = []
    for (backend, endpoint, method), group in pairs.groupby(["backend", "endpoint", "compare_method"]):
        for outcome in ("prospective_effect", "effect_change"):
            d = group.sort_values("seed")[outcome].to_numpy()
            lo, hi = seed_bootstrap(d, rng, 10000)
            rows.append(dict(backend=backend, endpoint=endpoint, compare_method=method,
                             comparison=outcome, n_seeds=len(d), mean_rmse_delta=d.mean(),
                             ci_low=lo, ci_high=hi, p_value=exact_sign_flip_pvalue(d)))
    result = pd.DataFrame(rows)
    result["bh_q_value"] = result.groupby(["backend", "comparison"]).p_value.transform(bh)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cell = sub.add_parser("validate-cell")
    cell.add_argument("--cell", type=Path, required=True)
    cell.add_argument("--split-root", type=Path, required=True)
    cell.add_argument("--seed", type=int, required=True)
    cell.add_argument("--endpoint", choices=ENDPOINTS, required=True)
    cell.add_argument("--backend", choices=BACKENDS, required=True)
    cell.add_argument("--max-round", type=int, default=10)
    analysis = sub.add_parser("compare")
    analysis.add_argument("--run-root", type=Path, default=Path("out_prospective"))
    analysis.add_argument("--split-root", type=Path, default=Path("outputs_splits_prospective/uniform_random"))
    analysis.add_argument("--locked-split-root", type=Path, default=Path("outputs_splits_final"))
    analysis.add_argument("--locked-mc", type=Path, default=Path("out_mc_dropout_paper_ready"))
    analysis.add_argument("--locked-ens", type=Path, default=Path("out_ensemble_paper_ready"))
    analysis.add_argument("--locked-paired", type=Path, default=Path(
        "analysis/final_paper_ready/paired_analysis/all_comparisons_per_seed.csv"))
    analysis.add_argument("--out-dir", type=Path, default=Path("analysis/prospective_protocol"))
    args = parser.parse_args()
    if args.command == "validate-cell":
        validate_cell(args.cell, split_path(args.split_root, args.seed, args.endpoint),
                      args.seed, args.endpoint, args.backend, args.max_round)
        return
    pairs = collect(args)
    summary = summarize(pairs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.out_dir / "paired_seed_effects.csv", index=False)
    summary.to_csv(args.out_dir / "paired_inference.csv", index=False)
    print(f"[complete] {len(pairs)} paired seed comparisons and {len(summary)} tests", flush=True)


if __name__ == "__main__":
    main()

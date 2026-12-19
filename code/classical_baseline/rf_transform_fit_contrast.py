#!/usr/bin/env python3
"""RF-backend transform-fit sensitivity contrast, in the prespecified form of
code/shared/transform_fit_sensitivity_analysis.py.

Reuses that study's statistical primitives verbatim (seed_bootstrap,
exact_sign_flip_pvalue, bh) so the RF arm is analyzed identically to the two
GNN backends and the two results can be reported in one table.

Arm mapping:
    out_rf_al/            == legacy_pool_fit            (transform_fit_scope=train_pool)
    out_rf_al_initlabel/  == target_stratified_initial_fit (scope=initial_labeled)

The RF study has no uniform-initial arm, so only the primary
`initial_fit_minus_legacy` contrast is computed.
"""
from __future__ import annotations

import argparse, csv, glob, itertools, json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "shared"))
from initialization_ablation_analysis import bh, exact_sign_flip_pvalue, seed_bootstrap  # noqa: E402

ARMS = {"legacy_pool_fit": "out_rf_al", "target_stratified_initial_fit": "out_rf_al_initlabel"}
METRICS = ("RMSE", "MAE")
# Methods shared with the GNN benchmark; coreset_weighted is RF-only and excluded
# from the cross-backend table.
COMPARE_METHODS = ("epistemic", "noiseaware", "covdrop", "batchbald", "badge", "coreset")


def collect(out_base: Path) -> pd.DataFrame:
    rows = []
    for arm, root in ARMS.items():
        pat = str(out_base / root / "outputs" / "cluster" / "*" / "*" / "*" / "metrics.csv")
        for path in glob.glob(pat):
            parts = path.split(os.sep)
            seed = int(parts[-4].replace("seed", ""))
            endpoint, method = parts[-3], parts[-2]
            with open(path) as fh:
                for rec in csv.DictReader(fh):
                    for metric in METRICS:
                        val = rec.get(metric)
                        if val not in ("", None):
                            rows.append(dict(arm=arm, endpoint=endpoint, seed=seed,
                                             method=method, metric=metric,
                                             round=int(rec["round"]), value=float(val)))
    return pd.DataFrame(rows)


def summaries(curves: pd.DataFrame) -> pd.DataFrame:
    keys = ["arm", "endpoint", "seed", "method", "metric"]
    out = []
    for key, grp in curves.groupby(keys, sort=True):
        grp = grp.sort_values("round")
        rounds = grp["round"].tolist()
        if rounds != list(range(len(rounds))):
            raise ValueError(f"Non-contiguous rounds: {key} -> {rounds}")
        last = rounds[-1]
        out.append(dict(zip(keys, key), summary="rounds_1_to_last_mean", last_round=last,
                        value=float(grp.loc[grp["round"] >= 1, "value"].mean())))
        out.append(dict(zip(keys, key), summary="final_round", last_round=last,
                        value=float(grp.iloc[-1].value)))
    return pd.DataFrame(out)


def al_effects(summary_frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["arm", "endpoint", "seed", "metric", "summary", "last_round"]
    wide = summary_frame.pivot(index=keys, columns="method", values="value").reset_index()
    out = []
    for method in COMPARE_METHODS:
        part = wide[keys].copy()
        part["compare_method"] = method
        part["al_minus_random"] = wide[method] - wide["random"]
        out.append(part)
    return pd.concat(out, ignore_index=True)


def contrasts(effects: pd.DataFrame) -> pd.DataFrame:
    keys = ["endpoint", "seed", "metric", "summary", "last_round", "compare_method"]
    wide = effects.pivot(index=keys, columns="arm", values="al_minus_random").reset_index()
    part = wide[keys].copy()
    part["contrast"] = "initial_fit_minus_legacy"
    part["difference_in_al_effect"] = (wide["target_stratified_initial_fit"]
                                       - wide["legacy_pool_fit"])
    return part


def infer(frame: pd.DataFrame, n_boot: int, bootstrap_seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(bootstrap_seed)
    keys = ["endpoint", "compare_method", "metric", "summary", "contrast"]
    rows = []
    for key, grp in frame.groupby(keys, sort=True):
        grp = grp.sort_values("seed")
        if grp.seed.tolist() != list(range(10)):
            raise ValueError(f"Expected seeds 0-9: {key} got {grp.seed.tolist()}")
        d = grp.difference_in_al_effect.to_numpy(float)
        lo, hi = seed_bootstrap(d, rng, n_boot)
        rows.append(dict(zip(keys, key), backend="random_forest", n_seeds=10,
                         mean_difference=float(d.mean()), ci_low=lo, ci_high=hi,
                         raw_p_value=exact_sign_flip_pvalue(d)))
    out = pd.DataFrame(rows)
    out["family"] = out.metric + ":" + out.summary + ":primary_pairwise"
    out["bh_q_value"] = np.nan
    for _, idx in out.groupby("family").groups.items():
        out.loc[idx, "bh_q_value"] = bh(out.loc[idx, "raw_p_value"])
    out["bh_significant"] = out.bh_q_value < 0.05
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_base", type=Path, default=Path("/home/hpc/users/jana.hristova/al2"))
    ap.add_argument("--out_dir", type=Path,
                    default=REPO / "analysis" / "rf_transform_fit_contrast")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--bootstrap_seed", type=int, default=20261217)
    args = ap.parse_args()

    curves = collect(args.out_base)
    if curves.empty:
        raise SystemExit("No RF metrics found under %s" % args.out_base)
    # Arm B covers only the non-identity-transform endpoints; restrict to the
    # endpoints present in BOTH arms so every contrast is paired.
    both = (set(curves[curves.arm == "legacy_pool_fit"].endpoint)
            & set(curves[curves.arm == "target_stratified_initial_fit"].endpoint))
    curves = curves[curves.endpoint.isin(both)]

    summary_frame = summaries(curves)
    effects = al_effects(summary_frame)
    contrast_frame = contrasts(effects)
    inference = infer(contrast_frame, args.n_boot, args.bootstrap_seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    curves.to_csv(args.out_dir / "learning_curves.csv", index=False)
    summary_frame.to_csv(args.out_dir / "per_seed_summaries.csv", index=False)
    effects.to_csv(args.out_dir / "per_seed_al_effects.csv", index=False)
    contrast_frame.to_csv(args.out_dir / "per_seed_contrasts.csv", index=False)
    inference.to_csv(args.out_dir / "paired_inference.csv", index=False)
    (args.out_dir / "analysis_config.json").write_text(json.dumps({
        "arms": ARMS, "backends": ["random_forest"],
        "endpoints": sorted(both), "methods": ["random"] + list(COMPARE_METHODS),
        "contrasts": [["initial_fit_minus_legacy", "target_stratified_initial_fit",
                       "legacy_pool_fit"]],
        "primary_metric": "RMSE", "primary_summary": "rounds_1_to_last_mean",
        "n_seeds": 10, "n_boot": args.n_boot, "bootstrap_seed": args.bootstrap_seed,
        "note": ("RF acquisition backend. Statistical primitives imported verbatim from "
                 "code/shared/initialization_ablation_analysis.py, matching the GNN "
                 "transform-fit sensitivity study. MBPB has 10 rounds (0-9) because its "
                 "pool exhausts; its curve summary averages rounds 1-9."),
    }, indent=2, sort_keys=True))

    pd.set_option("display.width", 200)
    prim = inference[(inference.metric == "RMSE")
                     & (inference.summary == "rounds_1_to_last_mean")]
    print("PRIMARY FAMILY: RMSE, rounds 1-last mean, contrast = initial_fit_minus_legacy")
    print(prim[["endpoint", "compare_method", "mean_difference", "ci_low", "ci_high",
                "raw_p_value", "bh_q_value", "bh_significant"]].to_string(index=False))
    print()
    print("tests=%d  BH-significant=%d  min q=%.4f"
          % (len(inference), int(inference.bh_significant.sum()), inference.bh_q_value.min()))
    print("wrote %s" % args.out_dir)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Analysis snapshot for the Random-Forest active-learning backend (Arm A).

Writes the tables behind the RF-versus-GNN claims:
  learning_curves.csv              per-round means, all backends
  random_arm_predictor_contrast.csv  RF - GNN on the random arm (paired; identical molecules)
  within_rf_vs_random.csv          method - matched random, within RF
  calibration_summary.csv          raw tree variance vs conformal, all backends
  method_ranking_agreement.csv     Spearman rho of method orderings across backends

Statistical primitives are imported from code/shared/initialization_ablation_analysis.py,
the same module used by the GNN transform-fit sensitivity study, so the seed
bootstrap, exact sign-flip p-values and BH correction are identical.
"""
from __future__ import annotations

import argparse, csv, glob, json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "shared"))
from initialization_ablation_analysis import bh, exact_sign_flip_pvalue, seed_bootstrap  # noqa: E402

SHARED_METHODS = ("random", "epistemic", "noiseaware", "covdrop", "batchbald", "badge", "coreset")
RF_ONLY_METHODS = ("coreset_weighted",)
METRIC_COLS = ("RMSE", "MAE", "PICP95", "AvgIntWidth", "NLL",
               "raw_picp95_test", "raw_avg_width_test")


def load(root: Path, backend: str) -> pd.DataFrame:
    rows = []
    for path in glob.glob(str(root / "outputs" / "cluster" / "*" / "*" / "*" / "metrics.csv")):
        parts = path.split(os.sep)
        seed = int(parts[-4].replace("seed", ""))
        endpoint, method = parts[-3], parts[-2]
        with open(path) as fh:
            for rec in csv.DictReader(fh):
                row = dict(backend=backend, endpoint=endpoint, method=method,
                           seed=seed, round=int(rec["round"]))
                for col in METRIC_COLS:
                    val = rec.get(col)
                    row[col] = float(val) if val not in ("", None) else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def final_per_seed(df: pd.DataFrame, col: str) -> pd.DataFrame:
    idx = df.groupby(["backend", "endpoint", "method", "seed"])["round"].idxmax()
    out = df.loc[idx, ["backend", "endpoint", "method", "seed", "round", col]]
    return out.rename(columns={col: "value", "round": "final_round"})


def paired_table(a: pd.DataFrame, b: pd.DataFrame, label: str, rng, n_boot: int) -> list[dict]:
    """a - b, paired on (endpoint, method, seed)."""
    keys = ["endpoint", "method", "seed"]
    merged = a.merge(b, on=keys, suffixes=("_a", "_b"))
    rows = []
    for (endpoint, method), grp in merged.groupby(["endpoint", "method"]):
        grp = grp.sort_values("seed")
        d = (grp.value_a - grp.value_b).to_numpy(float)
        if len(d) < 2 or np.isnan(d).any():
            continue
        lo, hi = seed_bootstrap(d, rng, n_boot)
        rows.append(dict(contrast=label, endpoint=endpoint, method=method, n_seeds=len(d),
                         mean_a=float(grp.value_a.mean()), mean_b=float(grp.value_b.mean()),
                         mean_difference=float(d.mean()),
                         relative_pct=float(100 * d.mean() / grp.value_b.mean()),
                         ci_low=lo, ci_high=hi, raw_p_value=exact_sign_flip_pvalue(d)))
    return rows


def spearman(x: list[float], y: list[float]) -> float:
    n = len(x)
    def rank(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    ra, rb = rank(x), rank(y)
    ma, mb = float(np.mean(ra)), float(np.mean(rb))
    num = sum((p - ma) * (q - mb) for p, q in zip(ra, rb))
    den = float(np.sqrt(sum((p - ma) ** 2 for p in ra) * sum((q - mb) ** 2 for q in rb)))
    return num / den if den else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rf_root", type=Path,
                    default=Path("/home/hpc/users/jana.hristova/al2/out_rf_al"))
    ap.add_argument("--mc_root", type=Path,
                    default=Path("/home/hpc/users/viktor.najdovski/manu/out_mc_dropout_paper_ready"))
    ap.add_argument("--ens_root", type=Path,
                    default=Path("/home/hpc/users/viktor.najdovski/manu/out_ensemble_paper_ready"))
    ap.add_argument("--out_dir", type=Path, default=REPO / "analysis" / "rf_active_learning")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--bootstrap_seed", type=int, default=20261217)
    args = ap.parse_args()

    frames = [load(args.rf_root, "random_forest"),
              load(args.mc_root, "mc_dropout"),
              load(args.ens_root, "deep_ensemble")]
    curves = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if curves.empty:
        raise SystemExit("no metrics found")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # --- per-round means -----------------------------------------------------
    agg = (curves.groupby(["backend", "endpoint", "method", "round"])
           .agg(n_seeds=("seed", "nunique"),
                **{f"{c}_mean": (c, "mean") for c in METRIC_COLS},
                **{f"{c}_std": (c, "std") for c in ("RMSE", "MAE", "PICP95")})
           .reset_index())
    agg.to_csv(args.out_dir / "learning_curves.csv", index=False)

    rng = np.random.default_rng(args.bootstrap_seed)
    rf_fin = final_per_seed(curves[curves.backend == "random_forest"], "RMSE")
    mc_fin = final_per_seed(curves[curves.backend == "mc_dropout"], "RMSE")
    en_fin = final_per_seed(curves[curves.backend == "deep_ensemble"], "RMSE")

    # --- random arm only: predictor contrast ---------------------------------
    rows = []
    rows += paired_table(rf_fin[rf_fin.method == "random"], mc_fin[mc_fin.method == "random"],
                         "random_forest_minus_mc_dropout", rng, args.n_boot)
    rows += paired_table(rf_fin[rf_fin.method == "random"], en_fin[en_fin.method == "random"],
                         "random_forest_minus_deep_ensemble", rng, args.n_boot)
    pred = pd.DataFrame(rows)
    pred["bh_q_value"] = np.nan
    for _, idx in pred.groupby("contrast").groups.items():
        pred.loc[idx, "bh_q_value"] = bh(pred.loc[idx, "raw_p_value"])
    pred["bh_significant"] = pred.bh_q_value < 0.05
    pred.to_csv(args.out_dir / "random_arm_predictor_contrast.csv", index=False)

    # --- within-RF: method minus matched random ------------------------------
    rand = rf_fin[rf_fin.method == "random"][["endpoint", "seed", "value"]]
    rows = []
    for method in list(SHARED_METHODS[1:]) + list(RF_ONLY_METHODS):
        part = rf_fin[rf_fin.method == method][["endpoint", "seed", "value"]]
        merged = part.merge(rand, on=["endpoint", "seed"], suffixes=("_m", "_r"))
        for endpoint, grp in merged.groupby("endpoint"):
            grp = grp.sort_values("seed")
            d = (grp.value_m - grp.value_r).to_numpy(float)
            if len(d) < 2:
                continue
            lo, hi = seed_bootstrap(d, rng, args.n_boot)
            rows.append(dict(endpoint=endpoint, method=method, n_seeds=len(d),
                             mean_random=float(grp.value_r.mean()),
                             mean_method=float(grp.value_m.mean()),
                             mean_difference=float(d.mean()), ci_low=lo, ci_high=hi,
                             raw_p_value=exact_sign_flip_pvalue(d)))
    within = pd.DataFrame(rows)
    within["bh_q_value"] = bh(within["raw_p_value"])
    within["bh_significant"] = within.bh_q_value < 0.05
    within.to_csv(args.out_dir / "within_rf_vs_random.csv", index=False)

    # --- calibration ---------------------------------------------------------
    cal = (curves[curves.method.isin(SHARED_METHODS)]
           .sort_values("round").groupby(["backend", "endpoint", "method", "seed"]).tail(1)
           .groupby(["backend", "endpoint"])
           .agg(conformal_picp95=("PICP95", "mean"), conformal_width=("AvgIntWidth", "mean"),
                raw_picp95=("raw_picp95_test", "mean"), raw_width=("raw_avg_width_test", "mean"),
                n_cells=("seed", "size"))
           .reset_index())
    cal.to_csv(args.out_dir / "calibration_summary.csv", index=False)

    # --- method ranking agreement -------------------------------------------
    rows = []
    for endpoint in sorted(curves.endpoint.unique()):
        scores = {}
        for backend in ("random_forest", "mc_dropout", "deep_ensemble"):
            frame = {"random_forest": rf_fin, "mc_dropout": mc_fin, "deep_ensemble": en_fin}[backend]
            s = (frame[(frame.endpoint == endpoint) & (frame.method.isin(SHARED_METHODS))]
                 .groupby("method").value.mean())
            scores[backend] = s
        common = sorted(set(scores["random_forest"].index) & set(scores["mc_dropout"].index)
                        & set(scores["deep_ensemble"].index))
        if len(common) < 3:
            continue
        rows.append(dict(
            endpoint=endpoint, n_methods=len(common),
            rho_rf_vs_mc=spearman([scores["random_forest"][m] for m in common],
                                  [scores["mc_dropout"][m] for m in common]),
            rho_rf_vs_ens=spearman([scores["random_forest"][m] for m in common],
                                   [scores["deep_ensemble"][m] for m in common]),
            rho_mc_vs_ens=spearman([scores["mc_dropout"][m] for m in common],
                                   [scores["deep_ensemble"][m] for m in common]),
            best_random_forest=scores["random_forest"][common].idxmin(),
            best_mc_dropout=scores["mc_dropout"][common].idxmin(),
            best_deep_ensemble=scores["deep_ensemble"][common].idxmin()))
    rank = pd.DataFrame(rows)
    rank.to_csv(args.out_dir / "method_ranking_agreement.csv", index=False)

    (args.out_dir / "analysis_config.json").write_text(json.dumps({
        "rf_root": str(args.rf_root), "mc_root": str(args.mc_root),
        "ens_root": str(args.ens_root),
        "shared_methods": list(SHARED_METHODS), "rf_only_methods": list(RF_ONLY_METHODS),
        "n_boot": args.n_boot, "bootstrap_seed": args.bootstrap_seed,
        "note": ("RF acquisition backend, Arm A (transform_fit_scope=train_pool). The random "
                 "arm selects molecules identical to both GNN backends in identical order, so "
                 "random_arm_predictor_contrast isolates the predictor. Non-random contrasts "
                 "across backends also differ in acquired molecules and, for coreset/badge, in "
                 "diversity space; interpret those within a backend."),
    }, indent=2, sort_keys=True))

    print("learning_curves rows      :", len(agg))
    print("predictor contrasts       : %d (BH-sig %d)" % (len(pred), int(pred.bh_significant.sum())))
    print("within-RF contrasts       : %d (BH-sig %d)" % (len(within), int(within.bh_significant.sum())))
    print("calibration rows          :", len(cal))
    print("ranking-agreement rows    :", len(rank))
    print("wrote", args.out_dir)


if __name__ == "__main__":
    main()

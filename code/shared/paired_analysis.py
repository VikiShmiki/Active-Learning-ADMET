#!/usr/bin/env python3
"""
Paired statistical analysis for the joint MC-Dropout / Deep Ensemble benchmark.

Three comparison modes (all run by default when both roots are supplied):

  1. within-A  : each non-random method vs random, within root_a (e.g. MC-Dropout)
  2. within-B  : each non-random method vs random, within root_b (e.g. Deep Ensemble)
  3. cross     : for each method, root_b vs root_a (i.e. Deep Ensemble vs MC-Dropout)

Pairs are aligned by (test_idx, smiles) so only molecules present in both files
contribute.  y_true values must agree to within 1e-8 after alignment.

Metric directions (lower-is-better unless stated):
  RMSE          lower is better
  MAE           lower is better
  PICP95        closer to 0.95 is better  (not simply lower)
  AvgIntWidth   lower is better (conditional on adequate coverage)
  NLL           lower is better (may be unstable; flag if |NLL| > 100)
  ACE95         lower is better  (= |PICP95 - 0.95|)

delta = compare_value - baseline_value, so:
  RMSE/MAE/NLL/AvgIntWidth/ACE95 : negative delta means compare is better
  PICP95                          : delta closer to 0 means compare is closer to target

Usage
-----
python paired_analysis.py \\
    --root_a out_mc_dropout_final --name_a mc_dropout \\
    --root_b out_ensemble_final   --name_b deep_ensemble \\
    --endpoints LogD,KSOL --seeds 0,1,2 \\
    --round final --n_boot 10000 --out_dir bootstrap_joint
"""

import os, re, math, json, argparse, warnings
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Environment hardening
# ---------------------------------------------------------------------------
_ENV_DEFAULTS = {
    "PYTHONUNBUFFERED": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}
for _k, _v in _ENV_DEFAULTS.items():
    os.environ.setdefault(_k, _v)

warnings.filterwarnings("ignore")
np.seterr(over="ignore", invalid="ignore", divide="ignore")

# ---------------------------------------------------------------------------
# Metric definitions
# ---------------------------------------------------------------------------
METRICS = ["RMSE", "MAE", "PICP95", "AvgIntWidth", "NLL", "ACE95"]

METRIC_DIRECTION = {
    "RMSE":         "lower_is_better",
    "MAE":          "lower_is_better",
    "PICP95":       "closer_to_0.95_is_better",
    "AvgIntWidth":  "lower_is_better_conditional_on_coverage",
    "NLL":          "lower_is_better_may_be_unstable",
    "ACE95":        "lower_is_better",
}

METRIC_BETTER_IF_NEGATIVE_DELTA = {
    "RMSE": True,
    "MAE": True,
    "PICP95": False,
    "AvgIntWidth": True,
    "NLL": True,
    "ACE95": True,
}

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def _pred_root(run_root: str, split_mode: str) -> str:
    return os.path.join(os.path.abspath(run_root), "outputs_predictions", split_mode)


def _round_file(run_root: str, split_mode: str, seed: int,
                endpoint: str, method: str, round_idx: int) -> str:
    return os.path.join(
        _pred_root(run_root, split_mode),
        f"seed{int(seed)}", endpoint, method,
        f"round{int(round_idx)}_test_predictions.csv",
    )


def discover_seeds(run_root: str, split_mode: str, endpoint: str):
    """Discover seeds with prediction folders for an endpoint."""

    root = _pred_root(run_root, split_mode)
    if not os.path.isdir(root):
        return []
    out = []
    for name in os.listdir(root):
        m = re.fullmatch(r"seed(\d+)", name)
        if not m:
            continue
        seed = int(m.group(1))
        if os.path.isdir(os.path.join(root, name, endpoint)):
            out.append(seed)
    return sorted(out)


def discover_methods(run_root: str, split_mode: str, seed: int, endpoint: str):
    """Discover acquisition methods available for one seed and endpoint."""

    sdir = os.path.join(_pred_root(run_root, split_mode), f"seed{int(seed)}", endpoint)
    if not os.path.isdir(sdir):
        return []
    return sorted([x for x in os.listdir(sdir) if os.path.isdir(os.path.join(sdir, x))])


def discover_rounds(run_root: str, split_mode: str, seed: int,
                    endpoint: str, method: str):
    """Discover prediction rounds available for a run key."""

    mdir = os.path.join(_pred_root(run_root, split_mode), f"seed{int(seed)}",
                        endpoint, method)
    if not os.path.isdir(mdir):
        return []
    out = []
    for name in os.listdir(mdir):
        m = re.fullmatch(r"round(\d+)_test_predictions\.csv", name)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def _parse_int_list(s: str):
    s = str(s).strip()
    if not s:
        return None
    out = []
    for p in s.split(","):
        p = p.strip()
        if not p:
            continue
        try:
            out.append(int(p))
        except Exception:
            pass
    return sorted(set(out)) or None


def _resolve_target_rounds(common_rounds, round_arg: str):
    if str(round_arg).lower() == "final":
        return [max(common_rounds)] if common_rounds else []
    if str(round_arg).lower() == "all":
        return list(common_rounds)
    try:
        r = int(round_arg)
        return [r] if r in common_rounds else []
    except Exception:
        return []

# ---------------------------------------------------------------------------
# Core metric and bootstrap helpers
# ---------------------------------------------------------------------------

_REQUIRED_COLS = [
    "test_idx", "smiles", "y_true", "y_true_t",
    "pred_mean_t", "y_pred", "lower", "upper",
    "aleatoric_var", "covered", "round",
]


def read_prediction_csv(path: str) -> pd.DataFrame:
    """Read a prediction CSV and verify required paired-analysis columns."""

    df = pd.read_csv(path)
    miss = [c for c in _REQUIRED_COLS if c not in df.columns]
    if miss:
        raise KeyError(f"Missing columns in {path}: {miss}")
    return df


def align_pair(df_base: pd.DataFrame, df_cmp: pd.DataFrame) -> pd.DataFrame:
    """Align two prediction tables by molecule and verify matching true labels."""

    key_cols = (["test_idx", "smiles"]
                if "test_idx" in df_base.columns and "test_idx" in df_cmp.columns
                else ["smiles"])
    keep = ["test_idx", "smiles", "y_true", "y_true_t", "pred_mean_t",
            "y_pred", "lower", "upper", "aleatoric_var", "total_var",
            "covered", "round", "labeled"]
    base = df_base[[c for c in keep if c in df_base.columns]].copy()
    cmpd = df_cmp[[c for c in keep if c in df_cmp.columns]].copy()
    merged = base.merge(cmpd, on=key_cols, suffixes=("_base", "_cmp"), how="inner")
    if len(merged) == 0:
        raise ValueError("No matched rows after merge on key columns.")
    yb = merged["y_true_base"].to_numpy(dtype=np.float64)
    yc = merged["y_true_cmp"].to_numpy(dtype=np.float64)
    if np.nanmax(np.abs(yb - yc)) > 1e-8:
        raise ValueError("Matched rows have non-identical y_true values.")
    return merged.sort_values(key_cols).reset_index(drop=True)


def make_side_arrays(merged: pd.DataFrame, suffix: str) -> dict:
    """Extract numeric arrays for one side of an aligned comparison."""

    y_true = merged[f"y_true_{suffix}"].to_numpy(dtype=np.float64)
    y_true_t = merged[f"y_true_t_{suffix}"].to_numpy(dtype=np.float64)
    pred_mean_t = merged[f"pred_mean_t_{suffix}"].to_numpy(dtype=np.float64)
    y_pred = merged[f"y_pred_{suffix}"].to_numpy(dtype=np.float64)
    lower = merged[f"lower_{suffix}"].to_numpy(dtype=np.float64)
    upper = merged[f"upper_{suffix}"].to_numpy(dtype=np.float64)
    var_col = (f"total_var_{suffix}"
               if f"total_var_{suffix}" in merged.columns
               else f"aleatoric_var_{suffix}")
    pred_var = np.maximum(merged[var_col].to_numpy(dtype=np.float64), 1e-12)
    pred_var = np.nan_to_num(pred_var, nan=1e-12, posinf=1e12, neginf=1e-12)
    covered = merged[f"covered_{suffix}"].to_numpy(dtype=np.float64)
    width = upper - lower
    abs_err = np.abs(y_true - y_pred)
    sq_err = (y_true - y_pred) ** 2
    nll = 0.5 * (np.log(2 * math.pi * pred_var)
                 + (y_true_t - pred_mean_t) ** 2 / (pred_var + 1e-12))
    return dict(
        y_true=y_true, y_pred=y_pred, lower=lower, upper=upper,
        pred_var=pred_var, covered=covered, width=width,
        abs_err=abs_err, sq_err=sq_err, nll=nll,
    )


def metric_from_arrays(side: dict) -> dict:
    """Compute all paired-analysis metrics from precomputed side arrays."""

    n = len(side["sq_err"])
    if n == 0:
        return {m: float("nan") for m in METRICS}
    rmse = float(np.sqrt(np.mean(side["sq_err"])))
    mae = float(np.mean(side["abs_err"]))
    picp = float(np.mean(side["covered"]))
    aiw = float(np.mean(side["width"]))
    nll_val = float(np.mean(side["nll"]))
    if not math.isfinite(nll_val):
        nll_val = float("nan")
    ace95 = float(abs(picp - 0.95))
    return {"RMSE": rmse, "MAE": mae, "PICP95": picp,
            "AvgIntWidth": aiw, "NLL": nll_val, "ACE95": ace95}


def summarize_pair(base_side: dict, cmp_side: dict) -> pd.DataFrame:
    """Return observed, molecule-aligned metrics for one paired seed."""

    n = len(base_side["sq_err"])
    if n == 0:
        raise ValueError("Empty matched test set.")
    obs_base = metric_from_arrays(base_side)
    obs_cmp = metric_from_arrays(cmp_side)
    return pd.DataFrame([
        {
            "metric": metric,
            "metric_direction": METRIC_DIRECTION[metric],
            "better_if_negative_delta": METRIC_BETTER_IF_NEGATIVE_DELTA[metric],
            "baseline_value": float(obs_base[metric]),
            "compare_value": float(obs_cmp[metric]),
            "observed_delta": float(obs_cmp[metric] - obs_base[metric]),
            "n_test": n,
        }
        for metric in METRICS
    ])


def bootstrap_pair(base_side: dict, cmp_side: dict,
                   n_boot: int, alpha: float,
                   rng: np.random.Generator,
                   chunk_size: int = 512):
    """
    Paired percentile bootstrap for a single (base, compare) pair.

    Returns (summary_df, samples_dict).
    delta = compare - baseline; negative delta means compare is better for
    lower-is-better metrics (RMSE, MAE, NLL, AvgIntWidth, ACE95).
    PICP95: delta closer to 0 means compare is closer to the 0.95 target.
    """
    n = len(base_side["sq_err"])
    if n == 0:
        raise ValueError("Empty matched test set.")
    obs_base = metric_from_arrays(base_side)
    obs_cmp = metric_from_arrays(cmp_side)
    obs_delta = {m: float(obs_cmp[m] - obs_base[m]) for m in METRICS}

    samples = {m: np.empty(n_boot, dtype=np.float64) for m in METRICS}
    pos = 0
    while pos < n_boot:
        b = min(chunk_size, n_boot - pos)
        idx = rng.integers(0, n, size=(b, n), endpoint=False)
        samples["RMSE"][pos:pos+b] = (
            np.sqrt(cmp_side["sq_err"][idx].mean(axis=1))
            - np.sqrt(base_side["sq_err"][idx].mean(axis=1))
        )
        samples["MAE"][pos:pos+b] = (
            cmp_side["abs_err"][idx].mean(axis=1)
            - base_side["abs_err"][idx].mean(axis=1)
        )
        picp_base_b = base_side["covered"][idx].mean(axis=1)
        picp_cmp_b = cmp_side["covered"][idx].mean(axis=1)
        samples["PICP95"][pos:pos+b] = picp_cmp_b - picp_base_b
        samples["AvgIntWidth"][pos:pos+b] = (
            cmp_side["width"][idx].mean(axis=1)
            - base_side["width"][idx].mean(axis=1)
        )
        samples["NLL"][pos:pos+b] = (
            cmp_side["nll"][idx].mean(axis=1)
            - base_side["nll"][idx].mean(axis=1)
        )
        samples["ACE95"][pos:pos+b] = (
            np.abs(picp_cmp_b - 0.95) - np.abs(picp_base_b - 0.95)
        )
        pos += b

    rows = []
    for m in METRICS:
        s = samples[m]
        lo, hi = float(np.quantile(s, alpha / 2.0)), float(np.quantile(s, 1.0 - alpha / 2.0))
        rows.append({
            "metric": m,
            "metric_direction": METRIC_DIRECTION[m],
            "better_if_negative_delta": METRIC_BETTER_IF_NEGATIVE_DELTA[m],
            "baseline_value": float(obs_base[m]),
            "compare_value": float(obs_cmp[m]),
            "observed_delta": float(obs_delta[m]),
            "ci_low": lo,
            "ci_high": hi,
            "prob_delta_le_0": float(np.mean(s <= 0.0)),
            "prob_delta_ge_0": float(np.mean(s >= 0.0)),
            "bootstrap_mean_delta": float(np.mean(s)),
            "bootstrap_std_delta": float(np.std(s, ddof=0)),
            "n_test": n,
        })
    return pd.DataFrame(rows), samples

# ---------------------------------------------------------------------------
# Per-comparison-type runners
# ---------------------------------------------------------------------------

def _run_within_comparisons(
    run_root: str,
    backend_name: str,
    split_mode: str,
    endpoints,
    seeds,
    baseline_method: str,
    round_arg: str,
    n_boot: int,
    alpha: float,
    chunk_size: int,
    rng_master: np.random.Generator,
    out_dir: str,
    save_boot_samples: bool = False,
):
    """
    For one backend root: compare every non-baseline method against baseline_method.
    Returns (per_seed_rows, skipped_rows, grouped_samples).
    """
    per_seed_rows = []
    skipped_rows = []
    grouped_samples = {}

    for endpoint in endpoints:
        if seeds is None:
            use_seeds = discover_seeds(run_root, split_mode, endpoint)
        else:
            use_seeds = seeds

        for seed in use_seeds:
            methods = discover_methods(run_root, split_mode, seed, endpoint)
            compare_methods = [m for m in methods if m != baseline_method]
            base_rounds_all = discover_rounds(run_root, split_mode, seed, endpoint, baseline_method)

            for cmp_method in compare_methods:
                cmp_rounds_all = discover_rounds(run_root, split_mode, seed, endpoint, cmp_method)
                common = sorted(set(base_rounds_all) & set(cmp_rounds_all))
                target_rounds = _resolve_target_rounds(common, round_arg)
                if not target_rounds:
                    skipped_rows.append({
                        "backend": backend_name, "endpoint": endpoint,
                        "baseline_method": baseline_method,
                        "compare_method": cmp_method, "seed": seed,
                        "round": round_arg, "reason": "no_common_rounds",
                    })
                    continue

                for round_idx in target_rounds:
                    base_path = _round_file(run_root, split_mode, seed, endpoint,
                                            baseline_method, round_idx)
                    cmp_path = _round_file(run_root, split_mode, seed, endpoint,
                                           cmp_method, round_idx)
                    if not os.path.isfile(base_path) or not os.path.isfile(cmp_path):
                        skipped_rows.append({
                            "backend": backend_name, "endpoint": endpoint,
                            "baseline_method": baseline_method,
                            "compare_method": cmp_method, "seed": seed,
                            "round": round_idx, "reason": "file_missing",
                        })
                        continue
                    try:
                        df_base = read_prediction_csv(base_path)
                        df_cmp = read_prediction_csv(cmp_path)
                        merged = align_pair(df_base, df_cmp)
                        base_side = make_side_arrays(merged, "base")
                        cmp_side = make_side_arrays(merged, "cmp")
                        pair_rng = np.random.default_rng(
                            int(rng_master.integers(0, 2**63 - 1))
                        )
                        if save_boot_samples:
                            summ_df, boot_samples = bootstrap_pair(
                                base_side, cmp_side, n_boot, alpha, pair_rng, chunk_size
                            )
                        else:
                            summ_df = summarize_pair(base_side, cmp_side)
                            boot_samples = None
                        round_label = ("final" if str(round_arg).lower() == "final"
                                       else str(int(round_idx)))
                        labeled_base = (int(df_base["labeled"].iloc[0])
                                        if "labeled" in df_base.columns and len(df_base)
                                        else None)
                        labeled_cmp = (int(df_cmp["labeled"].iloc[0])
                                       if "labeled" in df_cmp.columns and len(df_cmp)
                                       else None)
                        for _, row in summ_df.iterrows():
                            per_seed_rows.append({
                                "comparison_type": "within",
                                "backend": backend_name,
                                "endpoint": endpoint,
                                "baseline_method": baseline_method,
                                "compare_method": cmp_method,
                                "seed": seed,
                                "round": round_idx,
                                "round_label": round_label,
                                "baseline_labeled": labeled_base,
                                "compare_labeled": labeled_cmp,
                                **row.to_dict(),
                            })
                            if boot_samples is not None:
                                grouped_samples.setdefault(
                                    (backend_name, endpoint, cmp_method, round_label, row["metric"]),
                                    [],
                                ).append(boot_samples[row["metric"]])

                        if save_boot_samples:
                            _save_boot_samples(
                                boot_samples, out_dir,
                                f"within_{backend_name}__{endpoint}__{cmp_method}"
                                f"__seed{seed}__round{round_idx}",
                                endpoint, cmp_method, seed, round_idx,
                                baseline_method, n_boot,
                            )
                    except Exception as exc:
                        skipped_rows.append({
                            "backend": backend_name, "endpoint": endpoint,
                            "baseline_method": baseline_method,
                            "compare_method": cmp_method, "seed": seed,
                            "round": round_idx, "reason": f"error: {exc}",
                        })

    return per_seed_rows, skipped_rows, grouped_samples


def _run_cross_backend_comparisons(
    root_a: str, name_a: str,
    root_b: str, name_b: str,
    split_mode: str,
    endpoints,
    seeds,
    methods,
    round_arg: str,
    n_boot: int,
    alpha: float,
    chunk_size: int,
    rng_master: np.random.Generator,
    out_dir: str,
    save_boot_samples: bool = False,
):
    """
    For each method: compare root_b (name_b) vs root_a (name_a).
    delta = name_b_value - name_a_value.
    Returns (per_seed_rows, skipped_rows, grouped_samples).
    """
    per_seed_rows = []
    skipped_rows = []
    grouped_samples = {}

    for endpoint in endpoints:
        if seeds is None:
            seeds_a = set(discover_seeds(root_a, split_mode, endpoint))
            seeds_b = set(discover_seeds(root_b, split_mode, endpoint))
            use_seeds = sorted(seeds_a & seeds_b)
        else:
            use_seeds = seeds

        if methods is None:
            methods_a = set()
            methods_b = set()
            for seed in use_seeds:
                methods_a.update(discover_methods(root_a, split_mode, seed, endpoint))
                methods_b.update(discover_methods(root_b, split_mode, seed, endpoint))
            use_methods = sorted(methods_a & methods_b)
        else:
            use_methods = list(methods)

        for method in use_methods:
            for seed in use_seeds:
                rounds_a = discover_rounds(root_a, split_mode, seed, endpoint, method)
                rounds_b = discover_rounds(root_b, split_mode, seed, endpoint, method)
                common = sorted(set(rounds_a) & set(rounds_b))
                target_rounds = _resolve_target_rounds(common, round_arg)
                if not target_rounds:
                    skipped_rows.append({
                        "backend_base": name_a, "backend_compare": name_b,
                        "endpoint": endpoint, "method": method,
                        "seed": seed, "round": round_arg,
                        "reason": "no_common_rounds",
                    })
                    continue

                for round_idx in target_rounds:
                    path_a = _round_file(root_a, split_mode, seed, endpoint, method, round_idx)
                    path_b = _round_file(root_b, split_mode, seed, endpoint, method, round_idx)
                    if not os.path.isfile(path_a) or not os.path.isfile(path_b):
                        skipped_rows.append({
                            "backend_base": name_a, "backend_compare": name_b,
                            "endpoint": endpoint, "method": method,
                            "seed": seed, "round": round_idx, "reason": "file_missing",
                        })
                        continue
                    try:
                        df_a = read_prediction_csv(path_a)
                        df_b = read_prediction_csv(path_b)
                        merged = align_pair(df_a, df_b)
                        side_a = make_side_arrays(merged, "base")
                        side_b = make_side_arrays(merged, "cmp")
                        pair_rng = np.random.default_rng(
                            int(rng_master.integers(0, 2**63 - 1))
                        )
                        if save_boot_samples:
                            summ_df, boot_samples = bootstrap_pair(
                                side_a, side_b, n_boot, alpha, pair_rng, chunk_size
                            )
                        else:
                            summ_df = summarize_pair(side_a, side_b)
                            boot_samples = None
                        round_label = ("final" if str(round_arg).lower() == "final"
                                       else str(int(round_idx)))
                        for _, row in summ_df.iterrows():
                            per_seed_rows.append({
                                "comparison_type": "cross_backend",
                                "backend_base": name_a,
                                "backend_compare": name_b,
                                "endpoint": endpoint,
                                "method": method,
                                "seed": seed,
                                "round": round_idx,
                                "round_label": round_label,
                                **row.to_dict(),
                            })
                            if boot_samples is not None:
                                grouped_samples.setdefault(
                                    (endpoint, method, round_label, row["metric"]), []
                                ).append(boot_samples[row["metric"]])

                        if save_boot_samples:
                            _save_boot_samples(
                                boot_samples, out_dir,
                                f"cross__{name_a}_vs_{name_b}__{endpoint}"
                                f"__{method}__seed{seed}__round{round_idx}",
                                endpoint, method, seed, round_idx,
                                name_a, n_boot,
                            )
                    except Exception as exc:
                        skipped_rows.append({
                            "backend_base": name_a, "backend_compare": name_b,
                            "endpoint": endpoint, "method": method,
                            "seed": seed, "round": round_idx, "reason": f"error: {exc}",
                        })

    return per_seed_rows, skipped_rows, grouped_samples

# ---------------------------------------------------------------------------
# Across-seeds aggregation
# ---------------------------------------------------------------------------

def exact_sign_flip_pvalue(differences) -> float:
    """Exact two-sided paired randomization p-value for a mean difference."""

    d = np.asarray(differences, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return float("nan")
    if n > 20:
        raise ValueError("Exact sign-flip enumeration is limited to 20 pairs.")
    observed = abs(float(np.mean(d)))
    codes = np.arange(1 << n, dtype=np.uint64)[:, None]
    bits = ((codes >> np.arange(n, dtype=np.uint64)) & 1).astype(np.float64)
    randomized = ((2.0 * bits - 1.0) * d).mean(axis=1)
    tolerance = np.finfo(np.float64).eps * max(1.0, observed) * 16.0
    return float(np.mean(np.abs(randomized) >= observed - tolerance))


def exact_sign_test_pvalue(differences) -> float:
    """Exact two-sided binomial sign test, excluding zero differences."""

    d = np.asarray(differences, dtype=np.float64)
    d = d[np.isfinite(d) & (d != 0.0)]
    n = len(d)
    if n == 0:
        return 1.0
    k = int(np.sum(d > 0.0))
    tail_k = min(k, n - k)
    lower_tail = sum(math.comb(n, j) for j in range(tail_k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * lower_tail))


def seed_level_inference(differences, n_resamples: int, alpha: float,
                         rng: np.random.Generator) -> dict:
    """Inference for the mean of paired seed-level metric differences."""

    d = np.asarray(differences, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        raise ValueError("No finite seed-level differences.")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive.")
    idx = rng.integers(0, len(d), size=(n_resamples, len(d)), endpoint=False)
    samples = d[idx].mean(axis=1)
    return {
        "n_seeds": int(len(d)),
        "n_seed_resamples": int(n_resamples),
        "mean_observed_delta": float(np.mean(d)),
        "seed_bootstrap_mean_delta": float(np.mean(samples)),
        "seed_bootstrap_std_delta": float(np.std(samples, ddof=0)),
        "ci_low": float(np.quantile(samples, alpha / 2.0)),
        "ci_high": float(np.quantile(samples, 1.0 - alpha / 2.0)),
        "seed_resample_fraction_le_0": float(np.mean(samples <= 0.0)),
        "seed_resample_fraction_ge_0": float(np.mean(samples >= 0.0)),
        "exact_sign_flip_pvalue": exact_sign_flip_pvalue(d),
        "exact_sign_test_pvalue": exact_sign_test_pvalue(d),
        "n_nonzero_seed_differences": int(np.sum(d != 0.0)),
        "n_positive_seed_differences": int(np.sum(d > 0.0)),
        "n_negative_seed_differences": int(np.sum(d < 0.0)),
    }


def _aggregate_across_seeds(per_seed_rows: list, group_keys: list,
                             n_resamples: int, alpha: float,
                             rng: np.random.Generator) -> pd.DataFrame:
    """Compute uncertainty by resampling paired seed-level differences."""

    if not per_seed_rows:
        return pd.DataFrame()
    df = pd.DataFrame(per_seed_rows)
    aggregate_rows = []
    grouper = group_keys[0] if len(group_keys) == 1 else group_keys
    for key, sub in df.groupby(grouper, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        base_row = dict(zip(group_keys, key))
        sub = sub.sort_values("seed")
        finite = np.isfinite(sub["observed_delta"].to_numpy(dtype=np.float64))
        sub = sub.loc[finite]
        if sub.empty:
            continue
        inference = seed_level_inference(
            sub["observed_delta"].to_numpy(dtype=np.float64),
            n_resamples, alpha, rng,
        )
        rounds = sub["round"].astype(int)
        round_counts = {str(k): int(v) for k, v in rounds.value_counts().sort_index().items()}
        aggregate_rows.append({
            **base_row,
            "metric_direction": METRIC_DIRECTION.get(base_row.get("metric"), ""),
            "better_if_negative_delta": METRIC_BETTER_IF_NEGATIVE_DELTA.get(
                base_row.get("metric"), None
            ),
            **inference,
            "mean_baseline_value": float(sub["baseline_value"].mean()),
            "mean_compare_value": float(sub["compare_value"].mean()),
            "seed_ids": json.dumps([int(x) for x in sub["seed"]]),
            "seed_differences": json.dumps([float(x) for x in sub["observed_delta"]]),
            "round_selection_rule": (
                "per_seed_final_common_round"
                if str(base_row.get("round_label", "")).lower() == "final"
                else "requested_common_round"
            ),
            "actual_rounds": ",".join(round_counts),
            "round_counts": json.dumps(round_counts, sort_keys=True),
            "min_round": int(rounds.min()),
            "max_round": int(rounds.max()),
        })
    return pd.DataFrame(aggregate_rows)


def benjamini_hochberg(pvalues) -> np.ndarray:
    """Return Benjamini--Hochberg adjusted p-values in original row order."""

    p = np.asarray(pvalues, dtype=np.float64)
    q = np.full(p.shape, np.nan, dtype=np.float64)
    finite_idx = np.flatnonzero(np.isfinite(p))
    if len(finite_idx) == 0:
        return q
    finite_p = p[finite_idx]
    if np.any((finite_p < 0.0) | (finite_p > 1.0)):
        raise ValueError("p-values must lie in [0, 1].")
    order = np.argsort(finite_p, kind="stable")
    ranked = finite_p[order]
    m = len(ranked)
    adjusted = ranked * m / np.arange(1, m + 1, dtype=np.float64)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.minimum(adjusted, 1.0)
    restored = np.empty(m, dtype=np.float64)
    restored[order] = adjusted
    q[finite_idx] = restored
    return q


def add_multiple_testing_columns(aggregate_frames: dict, alpha: float) -> dict:
    """Assign prespecified hypothesis families and add BH-adjusted decisions.

    The primary RMSE correction is separate by backend (48 tests each), with an
    additional pooled 96-test sensitivity correction. Other within-backend
    metrics are separate by backend and metric (48 tests), and cross-backend
    comparisons are separate by metric (56 tests).
    """

    prepared = {}
    all_parts = []
    for output_name, frame in aggregate_frames.items():
        df = frame.copy()
        if df.empty:
            prepared[output_name] = df
            continue
        df["_output_name"] = output_name
        df["_output_row"] = np.arange(len(df), dtype=np.int64)
        is_cross = output_name == "cross_backend_mean_bootstrap.csv"
        if is_cross:
            df["hypothesis_family"] = "cross_backend:" + df["metric"].astype(str)
            df["expected_family_size"] = 56
        else:
            backend = df["backend"].astype(str)
            metric = df["metric"].astype(str)
            primary = metric == "RMSE"
            df["hypothesis_family"] = np.where(
                primary,
                "primary_within_backend_rmse:" + backend,
                "secondary_within_backend:" + backend + ":" + metric,
            )
            df["expected_family_size"] = 48
        df["raw_p_value"] = df["exact_sign_flip_pvalue"].astype(float)
        df["raw_p_value_method"] = "exact_two_sided_paired_sign_flip"
        df["decision_alpha"] = float(alpha)
        df["inference_condition"] = np.where(
            df["metric"].astype(str) == "AvgIntWidth",
            "conditional_on_adequate_coverage",
            "none",
        )
        all_parts.append(df)

    if not all_parts:
        return prepared
    combined = pd.concat(all_parts, ignore_index=True)
    combined["family_size"] = combined.groupby("hypothesis_family")[
        "raw_p_value"
    ].transform("count").astype(int)
    combined["bh_q_value"] = np.nan
    for _, idx in combined.groupby("hypothesis_family", sort=False).groups.items():
        combined.loc[idx, "bh_q_value"] = benjamini_hochberg(
            combined.loc[idx, "raw_p_value"].to_numpy(dtype=np.float64)
        )
    combined["raw_significant"] = combined["raw_p_value"] < alpha
    combined["bh_significant"] = combined["bh_q_value"] < alpha
    combined["raw_decision"] = np.where(
        combined["raw_significant"], "reject", "do_not_reject"
    )
    combined["bh_decision"] = np.where(
        combined["bh_significant"], "reject", "do_not_reject"
    )

    # Prespecified sensitivity analysis pools both 48-test within-backend RMSE
    # families. Empty fields make clear that it does not apply to other rows.
    sensitivity_mask = (
        combined["hypothesis_family"].str.startswith("primary_within_backend_rmse:")
    )
    sensitivity_size = int(sensitivity_mask.sum())
    combined["sensitivity_family"] = ""
    combined["sensitivity_family_size"] = pd.Series(pd.NA, index=combined.index, dtype="Int64")
    combined["sensitivity_bh_q_value"] = np.nan
    combined["sensitivity_bh_significant"] = pd.Series(
        pd.NA, index=combined.index, dtype="boolean"
    )
    combined["sensitivity_bh_decision"] = "not_applicable"
    if sensitivity_size:
        sensitivity_q = benjamini_hochberg(
            combined.loc[sensitivity_mask, "raw_p_value"].to_numpy(dtype=np.float64)
        )
        combined.loc[sensitivity_mask, "sensitivity_family"] = (
            "sensitivity_within_backend_rmse_pooled"
        )
        combined.loc[sensitivity_mask, "sensitivity_family_size"] = sensitivity_size
        combined.loc[sensitivity_mask, "sensitivity_bh_q_value"] = sensitivity_q
        sensitivity_reject = sensitivity_q < alpha
        combined.loc[sensitivity_mask, "sensitivity_bh_significant"] = sensitivity_reject
        combined.loc[sensitivity_mask, "sensitivity_bh_decision"] = np.where(
            sensitivity_reject, "reject", "do_not_reject"
        )

    helper_cols = ["_output_name", "_output_row"]
    for output_name, sub in combined.groupby("_output_name", sort=False):
        prepared[output_name] = (
            sub.sort_values("_output_row").drop(columns=helper_cols).reset_index(drop=True)
        )
    return prepared


def _save_boot_samples(boot_samples: dict, out_dir: str, tag: str,
                       endpoint: str, method: str, seed: int,
                       round_idx: int, baseline_method: str, n_boot: int):
    rows = []
    for m in METRICS:
        rows.append(pd.DataFrame({
            "endpoint": endpoint,
            "method": method,
            "baseline_method": baseline_method,
            "seed": seed,
            "round": round_idx,
            "metric": m,
            "boot_id": np.arange(n_boot, dtype=np.int64),
            "delta": boot_samples[m],
        }))
    pd.concat(rows, ignore_index=True).to_csv(
        os.path.join(out_dir, f"boot_samples__{tag}.csv"), index=False
    )

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    """Parse CLI arguments for paired bootstrap analysis."""

    ap = argparse.ArgumentParser(
        description=(
            "Paired bootstrap analysis: "
            "(1) within-A methods vs random, "
            "(2) within-B methods vs random, "
            "(3) cross-backend B vs A per method."
        )
    )
    ap.add_argument("--root_a", type=str, default=None,
                    help="Output root for backend A (e.g. out_mc_dropout_final).")
    ap.add_argument("--root_b", type=str, default=None,
                    help="Output root for backend B (e.g. out_ensemble_final).")
    ap.add_argument("--name_a", type=str, default="mc_dropout")
    ap.add_argument("--name_b", type=str, default="deep_ensemble")
    ap.add_argument("--split_mode", type=str, default="cluster")
    ap.add_argument("--endpoints", type=str, default="",
                    help="Comma-separated endpoint names. Empty = auto-discover.")
    ap.add_argument("--seeds", type=str, default="",
                    help="Comma-separated seed integers. Empty = auto-discover.")
    ap.add_argument("--methods", type=str, default="",
                    help="Comma-separated methods for cross comparison. Empty = auto-discover.")
    ap.add_argument("--baseline_method", type=str, default="random",
                    help="Baseline method for within-backend comparisons.")
    ap.add_argument("--round", type=str, default="final",
                    help="'final' (last available), 'all', or an integer round index.")
    ap.add_argument(
        "--n_boot", type=int, default=10000,
        help=("Number of paired-seed bootstrap resamples (and, only when "
              "--save_boot_samples is set, molecule-bootstrap resamples per seed)."),
    )
    ap.add_argument("--alpha", type=float, default=0.05,
                    help="Two-sided CI level: alpha/2 and 1-alpha/2 quantiles.")
    ap.add_argument("--chunk_size", type=int, default=512)
    ap.add_argument("--bootstrap_seed", type=int, default=12345)
    ap.add_argument("--within_only", action="store_true",
                    help="Run within-backend comparisons only (skip cross).")
    ap.add_argument("--cross_only", action="store_true",
                    help="Run cross-backend comparison only (skip within).")
    ap.add_argument("--save_boot_samples", action="store_true")
    ap.add_argument("--out_dir", type=str, default="bootstrap_joint")
    return ap.parse_args()


def main():
    """CLI entrypoint for within-backend and cross-backend paired analyses."""

    args = parse_args()

    if not args.root_a and not args.root_b:
        raise RuntimeError("Provide at least --root_a or --root_b.")
    if args.cross_only and (not args.root_a or not args.root_b):
        raise RuntimeError("--cross_only requires both --root_a and --root_b.")

    os.makedirs(args.out_dir, exist_ok=True)

    # Resolve endpoint list
    endpoints_raw = [e.strip() for e in args.endpoints.split(",") if e.strip()]
    seeds = _parse_int_list(args.seeds)
    methods = ([m.strip() for m in args.methods.split(",") if m.strip()]
               or None)

    # If endpoints not given, discover from whichever root(s) are provided
    if not endpoints_raw:
        eps = set()
        root_for_disc = args.root_a or args.root_b
        if root_for_disc:
            pred_r = _pred_root(root_for_disc, args.split_mode)
            if os.path.isdir(pred_r):
                for seed_dir in os.listdir(pred_r):
                    m = re.fullmatch(r"seed(\d+)", seed_dir)
                    if not m:
                        continue
                    sd = os.path.join(pred_r, seed_dir)
                    if os.path.isdir(sd):
                        for ep in os.listdir(sd):
                            if os.path.isdir(os.path.join(sd, ep)):
                                eps.add(ep)
        endpoints_raw = sorted(eps)
    if not endpoints_raw:
        print("[warn] No endpoints found or specified; nothing to do.", flush=True)
        return

    rng_master = np.random.default_rng(args.bootstrap_seed)

    all_per_seed = []
    all_skipped = []
    aggregate_outputs = {}

    # Save config
    cfg_record = {
        "root_a": str(args.root_a),
        "root_b": str(args.root_b),
        "name_a": args.name_a,
        "name_b": args.name_b,
        "split_mode": args.split_mode,
        "endpoints": endpoints_raw,
        "seeds": seeds,
        "methods": methods,
        "baseline_method": args.baseline_method,
        "round": args.round,
        "n_seed_resamples": args.n_boot,
        "n_molecule_bootstrap_resamples": (args.n_boot if args.save_boot_samples else 0),
        "alpha": args.alpha,
        "chunk_size": args.chunk_size,
        "bootstrap_seed": args.bootstrap_seed,
        "metric_directions": METRIC_DIRECTION,
    }
    with open(os.path.join(args.out_dir, "analysis_config.json"), "w") as f:
        json.dump(cfg_record, f, indent=2)

    # -----------------------------------------------------------------------
    # Within-backend comparisons
    # -----------------------------------------------------------------------
    if not args.cross_only:
        for root, name in [(args.root_a, args.name_a), (args.root_b, args.name_b)]:
            if not root:
                continue
            print(f"[within] {name}  root={root}", flush=True)
            rows, skipped, g_samples = _run_within_comparisons(
                run_root=root,
                backend_name=name,
                split_mode=args.split_mode,
                endpoints=endpoints_raw,
                seeds=seeds,
                baseline_method=args.baseline_method,
                round_arg=args.round,
                n_boot=args.n_boot,
                alpha=args.alpha,
                chunk_size=args.chunk_size,
                rng_master=rng_master,
                out_dir=args.out_dir,
                save_boot_samples=args.save_boot_samples,
            )
            all_per_seed.extend(rows)
            all_skipped.extend(skipped)

            if rows:
                per_df = pd.DataFrame(rows)
                per_df.to_csv(
                    os.path.join(args.out_dir, f"within_{name}_per_seed.csv"),
                    index=False,
                )
                agg = _aggregate_across_seeds(
                    rows,
                    group_keys=["backend", "endpoint", "compare_method", "round_label", "metric"],
                    n_resamples=args.n_boot,
                    alpha=args.alpha,
                    rng=rng_master,
                )
                if not agg.empty:
                    aggregate_outputs[f"within_{name}_mean_bootstrap.csv"] = agg
                print(f"  -> {len(rows)//len(METRICS)} pair×seed comparisons saved.", flush=True)
            else:
                print(f"  -> no within comparisons produced for {name}.", flush=True)

    # -----------------------------------------------------------------------
    # Cross-backend comparisons
    # -----------------------------------------------------------------------
    if not args.within_only and args.root_a and args.root_b:
        print(f"[cross] {args.name_b} vs {args.name_a}", flush=True)
        cross_rows, cross_skipped, cross_g = _run_cross_backend_comparisons(
            root_a=args.root_a, name_a=args.name_a,
            root_b=args.root_b, name_b=args.name_b,
            split_mode=args.split_mode,
            endpoints=endpoints_raw,
            seeds=seeds,
            methods=methods,
            round_arg=args.round,
            n_boot=args.n_boot,
            alpha=args.alpha,
            chunk_size=args.chunk_size,
            rng_master=rng_master,
            out_dir=args.out_dir,
            save_boot_samples=args.save_boot_samples,
        )
        all_per_seed.extend(cross_rows)
        all_skipped.extend(cross_skipped)

        if cross_rows:
            cross_df = pd.DataFrame(cross_rows)
            cross_df.to_csv(
                os.path.join(args.out_dir, "cross_backend_per_seed.csv"), index=False
            )
            cross_agg = _aggregate_across_seeds(
                cross_rows,
                group_keys=["endpoint", "method", "round_label", "metric"],
                n_resamples=args.n_boot,
                alpha=args.alpha,
                rng=rng_master,
            )
            if not cross_agg.empty:
                aggregate_outputs["cross_backend_mean_bootstrap.csv"] = cross_agg
            print(f"  -> {len(cross_rows)//len(METRICS)} pair×seed comparisons saved.", flush=True)
        else:
            print("  -> no cross-backend comparisons produced.", flush=True)

    # -----------------------------------------------------------------------
    # Prespecified multiple-testing families and combined output
    # -----------------------------------------------------------------------
    corrected_outputs = add_multiple_testing_columns(aggregate_outputs, args.alpha)
    for output_name, aggregate_df in corrected_outputs.items():
        aggregate_df.to_csv(os.path.join(args.out_dir, output_name), index=False)

    if all_per_seed:
        pd.DataFrame(all_per_seed).to_csv(
            os.path.join(args.out_dir, "all_comparisons_per_seed.csv"), index=False
        )
    if all_skipped:
        pd.DataFrame(all_skipped).to_csv(
            os.path.join(args.out_dir, "skipped.csv"), index=False
        )
        print(f"[warn] {len(all_skipped)} comparisons skipped — see skipped.csv", flush=True)

    print(f"[done] out_dir={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

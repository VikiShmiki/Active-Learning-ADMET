#!/usr/bin/env python3
"""Unified MC-Dropout active learning entrypoint.

Unified MC-Dropout runner; accepts endpoint selection through CLI arguments.

Usage (fast smoke):
    python code/mc_dropout/run_active_learning.py \\
        --mode fast --device cpu --seeds 0 --endpoints LogD \\
        --split_mode cluster --split_root /tmp/admet_splits_smoke \\
        --out_root /tmp/admet_mc_refactor_smoke \\
        --acq_methods random,epistemic --max_rounds 1

Usage (full paper run):
    python code/mc_dropout/run_active_learning.py \\
        --mode full --device cuda --seeds 0,1,2,3,4,5,6,7,8,9 \\
        --endpoints all \\
        --split_mode cluster --split_root outputs_splits_final \\
        --out_root out_mc_dropout_final \\
        --acq_methods random,epistemic,noiseaware,covdrop,batchbald,badge,coreset \\
        --max_rounds 10

Protocol invariants:
  - Shared immutable split artifacts (split_root required).
  - Transformer fitted on all train_pool labels.
  - Aux stats from full train_pool SMILES.
  - Training uses transformed targets (model.train() for MC passes).
  - Random acquisition RNG: base_seed = seed * 100000 + 17; rng += 9000.
  - Warm-start: one model persists across rounds; optimizer reset each round.
  - Calibration on validation data only (never test).
  - Metrics in original target units.
  - Backend metadata written to all output CSVs (for joint validation).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from sklearn import metrics as sk_metrics

_SCRIPT_DIR = Path(__file__).resolve().parent          # code/mc_dropout/
_CODE_DIR = _SCRIPT_DIR.parent                         # code/
_SHARED_DIR = _CODE_DIR / "shared"                    # code/shared/

for _d in (str(_CODE_DIR), str(_SHARED_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

_ENV_DEFAULTS = {
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONUNBUFFERED": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}
for _k, _v in _ENV_DEFAULTS.items():
    os.environ.setdefault(_k, _v)

warnings.filterwarnings("ignore")
np.seterr(over="ignore", invalid="ignore", divide="ignore")

import torch

from mc_dropout.mc_config import accuracy_config, epochs_for_round, finetune_patience
from mc_dropout.mc_predict import (
    AUX_DIM,
    BayesianGNN,
    apply_calibrator_bounds,
    build_graphs,
    compute_aux_stats,
    fit_calibrator,
    get_graph_embeddings,
    make_loader,
    make_transformer,
    mc_sample_matrix,
    predict_with_mc_dropout,
    resolve_device,
    select_batch_covdrop,
    select_coreset_batch,
    select_kmeanspp,
    set_all_seeds,
    train_model,
)

from final_protocol import ENDPOINT_SPECS, EndpointSpec, MC_DROPOUT_FINAL_ROOT, FINAL_SPLIT_ROOT
from prospective_targets import fit_prospective_target, inverse_point
from shared_splits import artifacts_exist, load_split_artifacts, parse_seeds, resolve_endpoint_specs

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    def _tqdm(it: Any, **kw: Any) -> Any:  # type: ignore[misc]
        return it


# ---------------------------------------------------------------------------
# Determinism helpers
# ---------------------------------------------------------------------------

def _set_torch_determinism() -> None:
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    except Exception:
        pass
    try:
        torch.set_float32_matmul_precision("highest")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _git_commit() -> str:
    try:
        import subprocess
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(_CODE_DIR.parent),
            capture_output=True, text=True, check=False,
        )
        return res.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Active learning loop — one (seed, endpoint_spec, method) combination
# ---------------------------------------------------------------------------

def run_al_for_method(
    *,
    seed: int,
    endpoint_spec: EndpointSpec,
    method: str,
    graphs: dict,
    aux_mean: torch.Tensor,
    aux_std: torch.Tensor,
    transformer: Any,
    artifacts: dict,
    cfg: dict[str, Any],
    device: str,
    out_root: str,
    split_mode: str,
    transform_fit_scope: str = "train_pool",
    prospective_fit: dict | None = None,
    git_commit: str = "unknown",
) -> list[dict[str, Any]]:
    """Run one seed/endpoint/method AL loop. Returns per-round metric dicts."""
    endpoint = endpoint_spec.label

    # Endpoint protocol dropout (currently 0.20 for every endpoint).
    dropout_rate = float(endpoint_spec.dropout)
    calibration_mode = str(endpoint_spec.calibration)

    # Backend metadata — written to every output row for joint validation
    mc_passes_acq = int(cfg["mc_passes_acq"])
    mc_passes_eval = int(cfg["mc_passes_eval"])
    backend_meta = dict(
        backend="mc_dropout",
        uncertainty_backend="mc_dropout",
        ensemble_size=0,
        member_seeds="NA",
        mc_passes_acq=mc_passes_acq,
        mc_passes_eval=mc_passes_eval,
    )

    # ── Split data ─────────────────────────────────────────────────────────
    initial_df = artifacts["initial_labeled"]
    pool_df = artifacts["pool"]
    val_df = artifacts["validation"]
    test_df = artifacts["test"]
    split_meta = artifacts["metadata"]

    labeled_smiles: list[str] = list(initial_df["smiles"].values)
    labeled_labels_raw: list[float] = list(initial_df["y_true"].astype(float).values)

    pool_smiles_all: list[str] = list(pool_df["smiles"].values)
    pool_label_map: dict[str, float] = {
        str(smi): float(y)
        for smi, y in zip(pool_df["smiles"].values, pool_df["y_true"].values)
    }
    pool_idx_map: dict[str, int] = {
        str(smi): int(idx)
        for smi, idx in zip(pool_df["smiles"].values, pool_df["train_pool_idx"].values)
    }

    y_val_raw = val_df["y_true"].to_numpy(dtype=np.float64)
    y_test_raw = test_df["y_true"].to_numpy(dtype=np.float64)
    y_test_t = transformer.transform(y_test_raw)
    test_idx_arr = test_df["test_idx"].to_numpy(dtype=np.int64)
    test_smiles = list(test_df["smiles"].values)
    val_smiles = list(val_df["smiles"].values)

    # ── Output dirs ────────────────────────────────────────────────────────
    pred_dir = os.path.join(out_root, "outputs_predictions", split_mode, f"seed{seed}", endpoint, method)
    acq_dir = os.path.join(out_root, "outputs_acquisition", split_mode, f"seed{seed}", endpoint, method)
    metrics_dir = os.path.join(out_root, "outputs", split_mode, f"seed{seed}", endpoint, method)
    meta_dir = os.path.join(out_root, "metadata", split_mode, f"seed{seed}", endpoint, method)
    for d in (pred_dir, acq_dir, metrics_dir, meta_dir):
        os.makedirs(d, exist_ok=True)

    # ── Deterministic RNG helpers ──────────────────────────────────────────
    base_seed = int(seed) * 100000 + 17
    # Random acquisition RNG — must match Deep Ensemble formula exactly
    rng = np.random.default_rng(base_seed + 9000)

    def reseed(stage: int, round_idx: int = 0) -> int:
        return set_all_seeds(base_seed + int(round_idx) * 100 + int(stage))

    # ── Graph helpers ──────────────────────────────────────────────────────
    aux_mean_c = aux_mean.clone()
    aux_std_c = aux_std.clone()

    def clone_with_y(smi: str, y_raw: float) -> Any:
        d = graphs[smi].clone()
        y_t = float(transformer.transform(np.array([y_raw], dtype=np.float64))[0])
        d.y = torch.tensor([y_t], dtype=torch.float)
        d.aux_mean = aux_mean_c.clone()
        d.aux_std = aux_std_c.clone()
        return d

    def clone_no_y(smi: str) -> Any:
        d = graphs[smi].clone()
        d.y = torch.tensor([0.0], dtype=torch.float)
        d.aux_mean = aux_mean_c.clone()
        d.aux_std = aux_std_c.clone()
        return d

    # ── Build loaders ──────────────────────────────────────────────────────
    val_list = [clone_with_y(smi, float(y)) for smi, y in zip(val_smiles, y_val_raw)]
    test_list = [clone_with_y(smi, float(y)) for smi, y in zip(test_smiles, y_test_raw)]
    val_loader = make_loader(val_list, cfg["batch_size_eval"], False, device)
    test_loader = make_loader(test_list, cfg["batch_size_eval"], False, device)

    loader_workers = int(cfg.get("loader_workers", 0))

    def build_train_loader(round_idx: int) -> Any:
        tr = [clone_with_y(smi, y) for smi, y in zip(labeled_smiles, labeled_labels_raw)]
        g = torch.Generator()
        g.manual_seed(reseed(1, round_idx))
        return make_loader(tr, cfg["batch_size_train"], True, device, workers=loader_workers, generator=g)

    # ── Write round-0 initial labeled CSV ──────────────────────────────────
    pd.DataFrame({
        "seed": [int(seed)] * len(labeled_smiles),
        "endpoint": [endpoint] * len(labeled_smiles),
        "method": [method] * len(labeled_smiles),
        "backend": ["mc_dropout"] * len(labeled_smiles),
        "round": [0] * len(labeled_smiles),
        "selection_rank": np.arange(len(labeled_smiles), dtype=np.int64),
        "smiles": labeled_smiles,
        "y_true": np.asarray(labeled_labels_raw, dtype=np.float64),
        "ensemble_size": [0] * len(labeled_smiles),
        "member_seeds": ["NA"] * len(labeled_smiles),
        "mc_passes_acq": [mc_passes_acq] * len(labeled_smiles),
        "mc_passes_eval": [mc_passes_eval] * len(labeled_smiles),
    }).to_csv(os.path.join(acq_dir, "round0_initial_labeled.csv"), index=False)

    # ── Build model (warm-start: persists across all rounds) ───────────────
    reseed(0, 0)
    model = BayesianGNN(
        hidden_dim=int(cfg["hidden_dim"]),
        gnn_layers=int(cfg["gnn_layers"]),
        dropout_rate=dropout_rate,
        use_pretrained=bool(cfg.get("use_pretrained", False)),
        pretrained_dim=0,
        atom_emb_dim=16,
        bond_emb_dims=(16, 8, 2),
        aux_dim=AUX_DIM,
        heteroscedastic=bool(cfg.get("heteroscedastic", True)),
        feature_view=str(cfg.get("feature_view", "fusion")),
    ).to(device)

    if cfg.get("compile_model", False) and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
        except Exception:
            pass

    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    opt_name = str(cfg.get("optimizer", "adamw")).lower()

    def make_optimizer(m: BayesianGNN) -> Any:
        if opt_name == "adamw":
            return torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        return torch.optim.Adam(m.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    # ── Round 0: initial training ──────────────────────────────────────────
    optimizer = make_optimizer(model)
    model = train_model(
        model, build_train_loader(0), val_loader, optimizer, device,
        num_epochs=epochs_for_round(len(labeled_smiles), cfg, is_initial=True),
        patience=int(cfg["patience"]),
        desc=f"{endpoint}|seed{seed}|init",
        grad_clip=float(cfg.get("grad_clip", 1.0)),
        scaler=scaler,
    )

    # ── Calibrate (round 0) ────────────────────────────────────────────────
    reseed(2, 0)
    mean_val, unc_val = predict_with_mc_dropout(
        model, val_loader, device, T=int(cfg["mc_passes_val"]),
        progress_desc=f"{endpoint}|seed{seed}|val MC r0",
    )
    total_var_val = np.maximum(unc_val["total_var"], 1e-12)
    calibrator = fit_calibrator(y_val_raw, mean_val, total_var_val, transformer, cfg, calibration_mode)
    _lower_t, _upper_t, _ = apply_calibrator_bounds(mean_val, total_var_val, calibrator)
    cov_val = float(np.mean(
        (y_val_raw >= transformer.inverse(_lower_t)) & (y_val_raw <= transformer.inverse(_upper_t))
    )) if len(y_val_raw) else float("nan")
    print(
        f"[{endpoint}|{method}|s{seed}|r0] calib mode={calibrator.get('mode')} "
        f"target={min(0.999, float(cfg['target_coverage']) + float(cfg.get('calib_val_margin', 0.0))):.3f} "
        f"achieved VAL PICP={cov_val:.3f}",
        flush=True,
    )

    # ── Evaluation helper (called every round) ─────────────────────────────
    results: list[dict[str, Any]] = []
    _round_t0 = [time.time()]

    def eval_and_save(round_idx: int, labeled_count: int) -> dict[str, Any]:
        reseed(3, round_idx)
        mean_test, unc_test = predict_with_mc_dropout(
            model, test_loader, device, T=int(cfg["mc_passes_test"]),
            progress_desc=f"{endpoint}|seed{seed}|test MC r{round_idx}",
        )
        total_var_test = np.maximum(unc_test["total_var"], 1e-12)
        lower_t, upper_t, interval_var_t = apply_calibrator_bounds(mean_test, total_var_test, calibrator)

        point = inverse_point(mean_test, transformer, prospective_fit)
        y_pred = np.nan_to_num(point, nan=0.0, posinf=0.0, neginf=0.0)
        lower = np.nan_to_num(transformer.inverse(lower_t), nan=0.0, posinf=0.0, neginf=0.0)
        upper = np.nan_to_num(transformer.inverse(upper_t), nan=0.0, posinf=0.0, neginf=0.0)
        lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)
        lower_t = np.nan_to_num(lower_t, nan=0.0, posinf=0.0, neginf=0.0)
        upper_t = np.nan_to_num(upper_t, nan=0.0, posinf=0.0, neginf=0.0)

        covered = ((y_test_raw >= lower) & (y_test_raw <= upper)).astype(np.int64)
        n = len(test_smiles)

        rmse = (
            float(np.sqrt(sk_metrics.mean_squared_error(y_test_raw, y_pred)))
            if n else float("nan")
        )
        mae = float(sk_metrics.mean_absolute_error(y_test_raw, y_pred)) if n else float("nan")
        picp = float(np.mean(covered)) if n else float("nan")
        aiw = float(np.mean(upper - lower)) if n else float("nan")
        pred_var = np.maximum(np.asarray(unc_test["total_var"], dtype=np.float64), 1e-12)
        pred_var = np.nan_to_num(pred_var, nan=1e-12, posinf=1e3, neginf=1e-12)
        nll = float(np.mean(
            0.5 * (np.log(2 * math.pi * pred_var) + (y_test_t - mean_test) ** 2 / (pred_var + 1e-12))
        ))
        ace95 = abs(picp - float(cfg.get("target_coverage", 0.95)))

        # Prediction CSV with full backend metadata schema
        pred_rec: dict[str, Any] = {
            "seed": [int(seed)] * n,
            "endpoint": [endpoint] * n,
            "backend": ["mc_dropout"] * n,
            "method": [method] * n,
            "round": [int(round_idx)] * n,
            "labeled": [int(labeled_count)] * n,
            "test_idx": test_idx_arr,
            "smiles": test_smiles,
            "y_true": y_test_raw,
            "y_true_t": y_test_t,
            "pred_mean_t": mean_test,
            "y_pred": y_pred,
            "lower_t": lower_t,
            "upper_t": upper_t,
            "lower": lower,
            "upper": upper,
            "aleatoric_var": np.asarray(unc_test["aleatoric_var"], dtype=np.float64),
            "epistemic_var": np.asarray(unc_test["epistemic_var"], dtype=np.float64),
            "total_var": np.asarray(unc_test["total_var"], dtype=np.float64),
            "interval_var_t": np.asarray(interval_var_t, dtype=np.float64),
            "mutual_info": np.asarray(unc_test["mutual_info"], dtype=np.float64),
            "covered": covered,
            "abs_error": np.abs(y_test_raw - y_pred),
            "sq_error": (y_test_raw - y_pred) ** 2,
            "calibration_mode": [str(calibrator.get("mode", ""))] * n,
            "uncertainty_backend": ["mc_dropout"] * n,
            "ensemble_size": [0] * n,
            "member_seeds": ["NA"] * n,
            "mc_passes_acq": [mc_passes_acq] * n,
            "mc_passes_eval": [mc_passes_eval] * n,
        }
        pd.DataFrame(pred_rec).to_csv(
            os.path.join(pred_dir, f"round{round_idx}_test_predictions.csv"), index=False
        )

        # Run metadata JSON
        run_meta: dict[str, Any] = {
            **backend_meta,
            "seed": int(seed),
            "endpoint": endpoint,
            "method": method,
            "round": int(round_idx),
            "labeled": int(labeled_count),
            "round_wall_time_sec": time.time() - _round_t0[0],
            "split_mode": split_mode,
            "split_artifact_paths": {k: str(v) for k, v in artifacts["paths"].items()},
            "initial_labeled_artifact_path": str(artifacts["paths"]["initial_labeled"]),
            "initial_size": int(len(initial_df)),
            "acq_size": int(cfg["acq_size"]),
            "max_rounds": int(cfg["max_rounds"]),
            "shortlist_multiplier": int(cfg.get("shortlist_multiplier", 10)),
            "target_transform": str(endpoint_spec.target_transform),
            "transform_fit_scope": transform_fit_scope,
            **({"prospective_target_fit": prospective_fit} if prospective_fit else {}),
            "calibration_mode": str(calibrator.get("mode", "")),
            "calibration_target_coverage": float(cfg.get("target_coverage", 0.95)),
            "warm_start_or_cold_start": "warm_start",
            "warm_start_scope": "single_model",
            "dataset": split_meta.get("dataset", "OpenADMET ExpansionRx"),
            "device": device,
            "cuda_available": bool(torch.cuda.is_available()),
            "git_commit_if_available": git_commit,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if cfg.get("ablation_variant"):
            run_meta["architecture_variant"] = cfg["ablation_variant"]
            run_meta["parameter_count"] = sum(p.numel() for p in model.parameters())
        os.makedirs(meta_dir, exist_ok=True)
        with open(os.path.join(meta_dir, f"round{round_idx}_run_meta.json"), "w") as fh:
            json.dump(run_meta, fh, indent=2, sort_keys=True)
            fh.write("\n")

        met = {
            "RMSE": rmse, "MAE": mae, "PICP95": picp,
            "AvgIntWidth": aiw, "NLL": nll, "ACE95": ace95,
            "round": round_idx, "labeled": labeled_count,
        }
        if cfg.get("ablation_variant"):
            train_eval_loader = make_loader(
                [clone_with_y(smi, y) for smi, y in zip(labeled_smiles, labeled_labels_raw)],
                cfg["batch_size_eval"], False, device,
            )
            reseed(7, round_idx)
            mean_train, _ = predict_with_mc_dropout(
                model, train_eval_loader, device, T=int(cfg["mc_passes_test"]),
            )
            met["train_RMSE"] = float(np.sqrt(sk_metrics.mean_squared_error(
                labeled_labels_raw, transformer.inverse(mean_train),
            )))
            met["validation_RMSE"] = float(np.sqrt(sk_metrics.mean_squared_error(
                y_val_raw, transformer.inverse(mean_val),
            )))
        print(
            f"[{endpoint}|{method}|s{seed}|r{round_idx}] "
            + "  ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in sorted(met.items())
            ),
            flush=True,
        )
        return met

    # ── Round 0 evaluation ─────────────────────────────────────────────────
    _round_t0[0] = time.time()
    results.append(eval_and_save(round_idx=0, labeled_count=len(labeled_smiles)))

    # ── AL rounds ──────────────────────────────────────────────────────────
    round_num = 0
    max_rounds = int(cfg["max_rounds"])
    acq_size = int(cfg["acq_size"])
    shortlist_mult = int(cfg.get("shortlist_multiplier", 10))
    ft_pat = finetune_patience(cfg)

    while pool_smiles_all and round_num < max_rounds:
        round_num += 1
        _round_t0[0] = time.time()
        k = min(acq_size, len(pool_smiles_all))

        # Screen entire pool with fast MC passes for acquisition pre-filter
        unl_list = [clone_no_y(smi) for smi in pool_smiles_all]
        unl_loader = make_loader(unl_list, cfg["batch_size_eval"], False, device, workers=loader_workers)
        reseed(4, round_num)
        _, unc_screen = predict_with_mc_dropout(
            model, unl_loader, device, T=int(cfg.get("acq_screen_T", 8)),
            progress_desc=f"{endpoint}|seed{seed}|r{round_num} screen",
        )
        pool_epistemic = np.asarray(unc_screen["epistemic_var"], dtype=np.float64)
        pool_ale_screen = np.asarray(unc_screen.get("aleatoric_var", np.zeros_like(pool_epistemic)), dtype=np.float64)

        # ── Acquisition method dispatch ────────────────────────────────────
        idx_rel: list[int]

        if method == "random":
            idx_rel = rng.permutation(len(pool_smiles_all))[:k].tolist()

        elif method == "epistemic":
            m_short = min(len(pool_smiles_all), k * shortlist_mult)
            idx_short = np.argsort(-pool_epistemic)[:m_short]
            short_list = [clone_no_y(pool_smiles_all[i]) for i in idx_short]
            short_loader = make_loader(short_list, cfg["batch_size_eval"], False, device, workers=loader_workers)
            reseed(6, round_num)
            _, unc_refine = predict_with_mc_dropout(
                model, short_loader, device, T=int(cfg["mc_passes_acq"]),
                progress_desc=f"{endpoint}|seed{seed}|r{round_num} epi refine",
            )
            scores = np.asarray(unc_refine["epistemic_var"], dtype=np.float64)
            idx_rel = [int(idx_short[i]) for i in np.argsort(-scores)[:k]]

        elif method in ("noiseaware", "noise_aware", "noise"):
            pool_ale = np.asarray(unc_screen.get("aleatoric_var", np.zeros_like(pool_epistemic)), dtype=np.float64)
            if not np.any(pool_ale > 0):
                pool_ale = np.ones_like(pool_epistemic)
            score_screen = pool_epistemic / np.maximum(pool_ale, 1e-12)
            m_short = min(len(pool_smiles_all), k * shortlist_mult)
            idx_short = np.argsort(-score_screen)[:m_short]
            short_list = [clone_no_y(pool_smiles_all[i]) for i in idx_short]
            short_loader = make_loader(short_list, cfg["batch_size_eval"], False, device, workers=loader_workers)
            reseed(5, round_num)
            _, unc_refine = predict_with_mc_dropout(
                model, short_loader, device, T=int(cfg["mc_passes_acq"]),
                progress_desc=f"{endpoint}|seed{seed}|r{round_num} noise refine",
            )
            epi = np.asarray(unc_refine.get("epistemic_var", np.zeros(len(idx_short), dtype=np.float64)), dtype=np.float64)
            ale = np.asarray(unc_refine.get("aleatoric_var", np.zeros_like(epi)), dtype=np.float64)
            if not np.any(ale > 0):
                ale = np.ones_like(epi)
            scores = epi / np.maximum(ale, 1e-12)
            idx_rel = [int(idx_short[i]) for i in np.argsort(-scores)[:k]]

        elif method == "covdrop":
            m_short = min(len(pool_smiles_all), k * shortlist_mult)
            idx_short = np.argsort(-pool_epistemic)[:m_short]
            short_list = [clone_no_y(pool_smiles_all[i]) for i in idx_short]
            short_loader = make_loader(short_list, cfg["batch_size_eval"], False, device, workers=loader_workers)
            reseed(7, round_num)
            all_runs = mc_sample_matrix(
                model, short_loader, device, T=int(cfg["mc_passes_acq"]),
                progress_desc=f"{endpoint}|seed{seed}|r{round_num} covdrop MC",
            )
            if all_runs.shape[0] < 2:
                cov_scores = all_runs.var(axis=0)
                idx_rel = [int(idx_short[i]) for i in np.argsort(-cov_scores)[:k]]
            else:
                Sigma = np.cov(all_runs, rowvar=False) + np.eye(all_runs.shape[1]) * 1e-9
                batch_sel = select_batch_covdrop(Sigma, k)
                idx_rel = [int(idx_short[i]) for i in batch_sel]

        elif method == "batchbald":
            m_short = min(len(pool_smiles_all), k * shortlist_mult)
            idx_short = np.argsort(-pool_epistemic)[:m_short]
            short_list = [clone_no_y(pool_smiles_all[i]) for i in idx_short]
            short_loader = make_loader(short_list, cfg["batch_size_eval"], False, device, workers=loader_workers)
            reseed(8, round_num)
            all_runs = mc_sample_matrix(
                model, short_loader, device, T=int(cfg["mc_passes_acq"]),
                progress_desc=f"{endpoint}|seed{seed}|r{round_num} batchbald MC",
            )
            if all_runs.shape[0] < 2:
                cov_scores = all_runs.var(axis=0)
                idx_rel = [int(idx_short[i]) for i in np.argsort(-cov_scores)[:k]]
            else:
                Sigma_ep = np.cov(all_runs, rowvar=False) + np.eye(all_runs.shape[1]) * 1e-9
                _, unc_ale = predict_with_mc_dropout(
                    model, short_loader, device, T=int(cfg["mc_passes_acq"]),
                    progress_desc=f"{endpoint}|seed{seed}|r{round_num} batchbald ale MC",
                )
                ale = np.asarray(unc_ale.get("aleatoric_var", np.zeros(Sigma_ep.shape[0], dtype=np.float64)), dtype=np.float64)
                if not np.any(ale > 0):
                    ale = np.ones(Sigma_ep.shape[0], dtype=np.float64)
                dinv = 1.0 / np.sqrt(np.maximum(ale, 1e-6))
                Sigma_n = (Sigma_ep * dinv[None, :]) * dinv[:, None]
                M_mat = np.eye(Sigma_n.shape[0]) + Sigma_n + np.eye(Sigma_n.shape[0]) * 1e-9
                batch_sel = select_batch_covdrop(M_mat, k)
                idx_rel = [int(idx_short[i]) for i in batch_sel]

        elif method == "badge":
            m_short = min(len(pool_smiles_all), k * shortlist_mult)
            idx_short = np.argsort(-pool_epistemic)[:m_short]
            short_list = [clone_no_y(pool_smiles_all[i]) for i in idx_short]
            short_loader = make_loader(short_list, cfg["batch_size_eval"], False, device, workers=loader_workers)
            h = get_graph_embeddings(model, short_loader, device, kind="h")
            w = np.sqrt(np.maximum(pool_epistemic[idx_short], 0.0)).reshape(-1, 1)
            G = h * w
            batch_sel = select_kmeanspp(G, k, rng)
            idx_rel = [int(idx_short[i]) for i in batch_sel]

        elif method == "coreset":
            labeled_list = [clone_no_y(smi) for smi in labeled_smiles]
            labeled_emb = get_graph_embeddings(
                model,
                make_loader(labeled_list, cfg["batch_size_eval"], False, device, workers=loader_workers),
                device, kind="g_x",
            ) if labeled_list else None
            pool_emb = get_graph_embeddings(model, unl_loader, device, kind="g_x")
            idx_rel = select_coreset_batch(
                labeled_emb, pool_emb, k,
                epistemic=pool_epistemic,
                weighted=bool(cfg.get("coreset_weighted", True)),
            )

        else:
            raise ValueError(f"Unknown acquisition method: {method!r}")

        idx_arr = np.array(idx_rel, dtype=int)
        new_smiles = [pool_smiles_all[i] for i in idx_arr]
        new_labels_raw = [pool_label_map[smi] for smi in new_smiles]
        new_pool_idx = [pool_idx_map.get(smi, -1) for smi in new_smiles]

        print(
            f"[{endpoint}|{method}|s{seed}|r{round_num}] "
            f"Pool epi mean={float(np.mean(pool_epistemic)):.4f} median={float(np.median(pool_epistemic)):.4f} | "
            f"Selected epi mean={float(np.mean(pool_epistemic[idx_arr])):.4f} median={float(np.median(pool_epistemic[idx_arr])):.4f}",
            flush=True,
        )

        # ── Uncertainty histogram ──────────────────────────────────────────
        if cfg.get("log_uncert_hist", True):
            unc_dir = os.path.join(out_root, "outputs_uncertainty", split_mode, endpoint, f"seed{seed}", method)
            os.makedirs(unc_dir, exist_ok=True)
            plt.figure(figsize=(8, 4))
            plt.subplot(1, 2, 1)
            plt.hist(pool_epistemic, bins=30)
            plt.title(f"Round {round_num} {method}: Pool")
            plt.xlabel("Epistemic var")
            plt.ylabel("Count")
            plt.subplot(1, 2, 2)
            plt.hist(pool_epistemic[idx_arr], bins=30)
            plt.title(f"Round {round_num} {method}: Selected")
            plt.xlabel("Epistemic var")
            plt.tight_layout()
            plt.savefig(os.path.join(unc_dir, f"round{round_num}_uncert_hist.png"))
            plt.close()

        # ── Save acquisition CSV ───────────────────────────────────────────
        pd.DataFrame({
            "seed": [int(seed)] * k,
            "endpoint": [endpoint] * k,
            "method": [method] * k,
            "backend": ["mc_dropout"] * k,
            "round": [int(round_num)] * k,
            "selection_rank": np.arange(k, dtype=np.int64),
            "pool_idx": new_pool_idx,
            "smiles": new_smiles,
            "true_label": np.asarray(new_labels_raw, dtype=np.float64),
            "epistemic_var": pool_epistemic[idx_arr],
            "aleatoric_var": pool_ale_screen[idx_arr],
            "total_var": np.asarray(unc_screen["total_var"], dtype=np.float64)[idx_arr],
            "mutual_info": np.asarray(unc_screen["mutual_info"], dtype=np.float64)[idx_arr],
            "ensemble_size": [0] * k,
            "member_seeds": ["NA"] * k,
            "mc_passes_acq": [mc_passes_acq] * k,
            "mc_passes_eval": [mc_passes_eval] * k,
        }).to_csv(os.path.join(acq_dir, f"round{round_num}_selected.csv"), index=False)

        # ── Update labeled / pool sets ─────────────────────────────────────
        selected_set = set(new_smiles)
        pool_smiles_all = [s for s in pool_smiles_all if s not in selected_set]
        labeled_smiles.extend(new_smiles)
        labeled_labels_raw.extend(new_labels_raw)

        # ── Fine-tune (warm-start: continue from current model weights) ────
        optimizer = make_optimizer(model)
        model = train_model(
            model, build_train_loader(round_num), val_loader, optimizer, device,
            num_epochs=epochs_for_round(len(labeled_smiles), cfg, is_initial=False),
            patience=ft_pat,
            desc=f"{endpoint}|seed{seed}|r{round_num}",
            grad_clip=float(cfg.get("grad_clip", 1.0)),
            scaler=scaler,
        )

        # ── Recalibrate on validation ──────────────────────────────────────
        reseed(2, round_num)
        mean_val, unc_val = predict_with_mc_dropout(
            model, val_loader, device, T=int(cfg["mc_passes_val"]),
            progress_desc=f"{endpoint}|seed{seed}|val MC r{round_num}",
        )
        total_var_val = np.maximum(unc_val["total_var"], 1e-12)
        calibrator = fit_calibrator(y_val_raw, mean_val, total_var_val, transformer, cfg, calibration_mode)
        _lt, _ut, _ = apply_calibrator_bounds(mean_val, total_var_val, calibrator)
        cov_val = float(np.mean(
            (y_val_raw >= transformer.inverse(_lt)) & (y_val_raw <= transformer.inverse(_ut))
        )) if len(y_val_raw) else float("nan")
        print(
            f"[{endpoint}|{method}|s{seed}|r{round_num}] calib mode={calibrator.get('mode')} "
            f"VAL PICP={cov_val:.3f}",
            flush=True,
        )

        results.append(eval_and_save(round_idx=round_num, labeled_count=len(labeled_smiles)))

        if not pool_smiles_all:
            break
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# CLI and main driver
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Unified MC-Dropout active learning")
    ap.add_argument("--endpoints", default="all",
                    help="Comma-separated endpoint labels, aliases, or 'all'.")
    ap.add_argument("--seeds", default="0",
                    help="Comma-separated seed integers.")
    ap.add_argument("--split_mode", default="cluster", choices=["cluster", "scaffold", "random"])
    ap.add_argument("--transform_fit_scope", default="train_pool",
                    choices=["train_pool", "initial_labeled"],
                    help="Fit the fixed target transform on all train-pool labels (legacy) or only initial labels.")
    ap.add_argument("--prospective_targets", action="store_true",
                    help="Select and fit targets from the verified uniform initial labels.")
    ap.add_argument("--mode", default="paper", choices=["paper", "fast", "full"],
                    help="Training config mode.")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--acq_methods",
                    default="random,epistemic,noiseaware,covdrop,batchbald,badge,coreset",
                    help="Comma-separated acquisition methods.")
    ap.add_argument("--max_rounds", type=int, default=None, help="Override max AL rounds.")
    ap.add_argument("--acq_size", type=int, default=None, help="Override acquisition batch size.")
    ap.add_argument("--initial_size", type=int, default=None,
                    help="Override initial labeled set size (informational; actual size from split artifacts).")
    ap.add_argument("--shortlist_multiplier", type=int, default=None)
    ap.add_argument("--out_root", default=MC_DROPOUT_FINAL_ROOT)
    ap.add_argument("--split_root", default=FINAL_SPLIT_ROOT,
                    help="Shared immutable split artifact root (required for protocol-matched runs).")
    ap.add_argument("--data_root", default=None,
                    help="Unused; included for CLI compatibility.")
    ap.add_argument("--no_uncert_hist", action="store_true")
    ap.add_argument("--ablation_variant",
                    choices=("fusion", "graph", "fingerprint", "descriptors", "single_head"),
                    help="Run a separate architecture sensitivity arm with per-round train/validation RMSE.")
    args = ap.parse_args()
    if args.prospective_targets and args.transform_fit_scope != "initial_labeled":
        ap.error("--prospective_targets needs --transform_fit_scope initial_labeled")
    if args.ablation_variant and not {
        method.strip() for method in args.acq_methods.split(",") if method.strip()
    } <= {"random", "epistemic"}:
        ap.error("Architecture ablation supports random and epistemic acquisition only")
    return args


def main() -> None:
    """Parse CLI arguments and run the unified MC-Dropout active-learning loop."""

    t0 = time.time()
    args = _parse_args()
    device = resolve_device(args.device)
    _set_torch_determinism()

    cfg = accuracy_config(mode=args.mode)
    if args.ablation_variant:
        cfg["ablation_variant"] = args.ablation_variant
        cfg["feature_view"] = ("fusion" if args.ablation_variant == "single_head"
                               else args.ablation_variant)
        cfg["heteroscedastic"] = args.ablation_variant != "single_head"
    if args.max_rounds is not None:
        cfg["max_rounds"] = int(args.max_rounds)
    if args.acq_size is not None:
        cfg["acq_size"] = int(args.acq_size)
    if args.shortlist_multiplier is not None:
        cfg["shortlist_multiplier"] = int(args.shortlist_multiplier)
    if args.no_uncert_hist:
        cfg["log_uncert_hist"] = False

    seeds = parse_seeds(args.seeds)
    endpoint_specs = resolve_endpoint_specs(args.endpoints)
    acq_methods = [m.strip() for m in args.acq_methods.split(",") if m.strip()]
    out_root = str(args.out_root)
    split_root = str(args.split_root)
    split_mode = str(args.split_mode)
    git_commit = _git_commit()

    os.makedirs(out_root, exist_ok=True)

    print(
        f"[mc_dropout] mode={args.mode} device={device} "
        f"seeds={seeds} endpoints={[s.label for s in endpoint_specs]} "
        f"methods={acq_methods} max_rounds={cfg['max_rounds']} "
        f"split_root={split_root} out_root={out_root}",
        flush=True,
    )

    all_results: dict[str, dict[str, list]] = {}

    for seed in _tqdm(seeds, desc="Seeds"):
        seed = int(seed)
        for ep_spec in _tqdm(endpoint_specs, desc="Endpoints", leave=False):
            endpoint = ep_spec.label

            if not artifacts_exist(split_root, split_mode, seed, endpoint):
                print(
                    f"[WARN] Split artifacts missing: seed={seed} endpoint={endpoint} "
                    f"split_root={split_root}. Run shared_splits.py first. Skipping.",
                    flush=True,
                )
                continue

            artifacts = load_split_artifacts(split_root, split_mode, seed, endpoint)
            train_pool_df = artifacts["train_pool"]

            # Build graphs from all SMILES in this endpoint/seed
            all_smiles = list(dict.fromkeys(
                list(train_pool_df["smiles"].values)
                + list(artifacts["validation"]["smiles"].values)
                + list(artifacts["test"]["smiles"].values)
            ))
            graphs = build_graphs(all_smiles)

            # Aux stats from the full train_pool SMILES
            aux_mean, aux_std = compute_aux_stats(graphs, list(train_pool_df["smiles"].values))

            fit_labels = (artifacts["initial_labeled"] if args.transform_fit_scope == "initial_labeled"
                          else train_pool_df)["y_true"].to_numpy(dtype=np.float64)
            prospective_fit = None
            if args.prospective_targets:
                ep_spec, transformer, prospective_fit = fit_prospective_target(
                    ep_spec, artifacts, make_transformer)
                print(f"[prospective] {endpoint} seed={seed} family={ep_spec.target_transform}",
                      flush=True)
            else:
                transformer = make_transformer(ep_spec.target_transform).fit(fit_labels)

            # Per-endpoint c_hi override for calibration
            if hasattr(ep_spec, "c_hi") and ep_spec.c_hi is not None:
                cfg["c_hi"] = float(ep_spec.c_hi)
            else:
                # reset to mode default in case previous endpoint changed it
                cfg["c_hi"] = accuracy_config(args.mode)["c_hi"]

            all_results.setdefault(endpoint, {})
            for method in _tqdm(acq_methods, desc="Methods", leave=False):
                print(f"\n[mc_dropout] seed={seed} endpoint={endpoint} method={method}", flush=True)
                res = run_al_for_method(
                    seed=seed,
                    endpoint_spec=ep_spec,
                    method=method,
                    graphs=graphs,
                    aux_mean=aux_mean,
                    aux_std=aux_std,
                    transformer=transformer,
                    artifacts=artifacts,
                    cfg=cfg,
                    device=device,
                    out_root=out_root,
                    split_mode=split_mode,
                    transform_fit_scope=args.transform_fit_scope,
                    prospective_fit=prospective_fit,
                    git_commit=git_commit,
                )
                df_res = pd.DataFrame(res)
                all_results[endpoint].setdefault(method, []).append(df_res)

                mpath = os.path.join(out_root, "outputs", split_mode, f"seed{seed}", endpoint, method, "metrics.csv")
                os.makedirs(os.path.dirname(mpath), exist_ok=True)
                df_res.to_csv(mpath, index=False)

                if len(df_res):
                    last = df_res.iloc[-1]
                    keys = ["RMSE", "MAE", "PICP95", "AvgIntWidth", "NLL", "ACE95", "labeled", "round"]
                    print(
                        f"[{endpoint}|{method}|s{seed}] FINAL  "
                        + "  ".join(
                            f"{k}={last[k]:.5f}" if k in last and isinstance(last[k], float) else f"{k}={last.get(k, '?')}"
                            for k in keys
                        ),
                        flush=True,
                    )

            del graphs
            gc.collect()

    # ── Per-method summary (mean ± std across seeds) ───────────────────────
    for endpoint, methods_dict in all_results.items():
        for method, list_dfs in methods_dict.items():
            if not list_dfs:
                continue
            rounds_all = sorted({int(r) for df in list_dfs for r in df["round"].values})
            rows_summary = []
            for r in rounds_all:
                metric_rows = []
                for df in list_dfs:
                    sub = df[df["round"] == r]
                    if len(sub):
                        metric_rows.append(sub.iloc[0])
                if not metric_rows:
                    continue
                entry: dict[str, Any] = {"round": r}
                for mk in ("RMSE", "MAE", "PICP95", "AvgIntWidth", "NLL", "ACE95", "labeled"):
                    if mk not in metric_rows[0]:
                        continue
                    vals = np.array([float(row[mk]) for row in metric_rows], dtype=np.float64)
                    entry[f"{mk}_mean"] = float(np.mean(vals))
                    entry[f"{mk}_std"] = float(np.std(vals, ddof=0))
                rows_summary.append(entry)
            if not rows_summary:
                continue
            summary_df = pd.DataFrame(rows_summary).sort_values("round")
            sdir = os.path.join(out_root, "outputs_summary", split_mode, endpoint, method)
            os.makedirs(sdir, exist_ok=True)
            summary_df.to_csv(os.path.join(sdir, "metrics_mean_std.csv"), index=False)

    dt = time.time() - t0
    print(f"\n[done] wall_time_sec={dt:.2f}  out_root={out_root}", flush=True)


if __name__ == "__main__":
    main()

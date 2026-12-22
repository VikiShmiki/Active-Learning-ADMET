#!/usr/bin/env python3
"""Deep Ensemble active learning loop — random, epistemic, noiseaware, covdrop, batchbald, badge, coreset.

Usage:
    python code/ensemble/run_active_learning.py \\
        --mode fast --device cpu --seeds 0 \\
        --split_mode cluster --ensemble_size 2 \\
        --acq_methods random,epistemic,noiseaware,covdrop,batchbald,badge,coreset \\
        --max_rounds 1 --out_root /tmp/admet_de_smoke

Protocol invariants:
    - Loads shared immutable split artifacts created by shared_splits.py.
    - Random acquisition uses the same RNG seed formula as MC-Dropout so
      random selections are backend-independent for the same seed/endpoint/round.
    - All M members use eval() + no_grad during inference (no MC passes).
    - Calibration uses validation data only (never test).
    - Target transform is fit on all train_pool labels.
    - Warm-start: each member independently continues from its best-val
      checkpoint across AL rounds.
    - mc_passes_acq = mc_passes_eval = 0 (Deep Ensemble: no stochastic passes).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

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

_SCRIPT_DIR = Path(__file__).resolve().parent   # code/ensemble/
_SHARED_DIR = _SCRIPT_DIR.parent / "shared"    # code/shared/
for _d in (str(_SCRIPT_DIR), str(_SHARED_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

# Deep Ensemble protocol modules (must be on PYTHONPATH).
from ensemble_config import ensemble_accuracy_config, epochs_for_round, finetune_patience
from ensemble_predict import predict_ensemble, ensemble_backend_metadata, build_prediction_record
from ensemble_calibration import calibrate_on_validation, apply_calibrator_bounds, compute_metrics
from final_protocol import FINAL_SPLIT_ROOT, DEEP_ENSEMBLE_FINAL_ROOT, member_seeds_for_experiment
from prospective_targets import fit_prospective_target, inverse_point
from shared_splits import (
    load_split_artifacts,
    artifacts_exist,
    parse_seeds,
    resolve_endpoint_specs,
)
from train_deep_ensemble import (
    build_ensemble_members,
    embed_member_deterministic,
    make_member_optimizer,
    make_member_scalers,
    make_loader,
    train_member,
    set_member_seeds,
    AUX_DIM,
    FP_DIM,
    RD_DIM,
)

# Heavy ML / chemistry imports (require Singularity env).
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors
from rdkit.Chem import rdFingerprintGenerator as rfg
from torch_geometric.utils.smiles import from_smiles

try:
    from sklearn.preprocessing import PowerTransformer as _PowerTransformer
    _HAS_PT = True
except ImportError:
    _HAS_PT = False

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    def _tqdm(it: Any, **kw: Any) -> Any:  # type: ignore[misc]
        return it

# ---------------------------------------------------------------------------
# Target transformer classes — minimal ports from mc-dropout scripts.
# Source attributions preserved for protocol-drift detection.
# ---------------------------------------------------------------------------

def _safe_arr(
    x: Any,
    fill: float = 0.0,
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = np.nan_to_num(x, nan=fill, posinf=fill, neginf=fill)
    if clip_min is not None or clip_max is not None:
        x = np.clip(x, clip_min, clip_max)
    return x


class IdentityTransformer:
    """Source: mc-logd.py IdentityTransformer."""
    def fit(self, y: Any) -> "IdentityTransformer":
        return self
    def transform(self, y: Any) -> np.ndarray:
        return _safe_arr(y, fill=0.0)
    def inverse(self, z: Any) -> np.ndarray:
        return _safe_arr(z, fill=0.0)


class YeoJohnsonTransformer:
    """Source: mc-hlm.py YeoJohnsonTransformer (standardize=True, z_clip=80)."""
    def __init__(self, standardize: bool = True, z_clip: float = 80.0, y_clip_abs: float = 1e6) -> None:
        self.standardize = standardize
        self.z_clip = float(z_clip)
        self.y_clip_abs = float(y_clip_abs)
        self._pt: Any = None
    def fit(self, y: Any) -> "YeoJohnsonTransformer":
        if not _HAS_PT:
            return self
        self._pt = _PowerTransformer(method="yeo-johnson", standardize=self.standardize)
        self._pt.fit(np.asarray(y, dtype=np.float64).reshape(-1, 1))
        return self
    def transform(self, y: Any) -> np.ndarray:
        if self._pt is None:
            return _safe_arr(y, fill=0.0)
        z = self._pt.transform(np.asarray(y, dtype=np.float64).reshape(-1, 1)).reshape(-1)
        return _safe_arr(z, fill=0.0)
    def inverse(self, z: Any) -> np.ndarray:
        if self._pt is None:
            return _safe_arr(z, fill=0.0)
        zc = _safe_arr(z, fill=0.0, clip_min=-self.z_clip, clip_max=self.z_clip).reshape(-1, 1)
        y = self._pt.inverse_transform(zc).reshape(-1)
        return _safe_arr(y, fill=0.0, clip_min=-self.y_clip_abs, clip_max=self.y_clip_abs)


class YeoJohnsonBoundedTransformer:
    """Source: mc-mbpb.py YeoJohnsonTransformer (bounded 0–100 variant)."""
    def __init__(self, standardize: bool = True, z_clip: float = 10.0, y_min: float = 0.0, y_max: float = 100.0) -> None:
        self.standardize = standardize
        self.z_clip = float(z_clip)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self._pt: Any = None
    def fit(self, y: Any) -> "YeoJohnsonBoundedTransformer":
        if not _HAS_PT:
            return self
        self._pt = _PowerTransformer(method="yeo-johnson", standardize=self.standardize)
        self._pt.fit(np.asarray(y, dtype=np.float64).reshape(-1, 1))
        return self
    def transform(self, y: Any) -> np.ndarray:
        if self._pt is None:
            return _safe_arr(y, fill=0.0)
        z = self._pt.transform(np.asarray(y, dtype=np.float64).reshape(-1, 1)).reshape(-1)
        return _safe_arr(z, fill=0.0)
    def inverse(self, z: Any) -> np.ndarray:
        if self._pt is None:
            return _safe_arr(z, fill=self.y_min, clip_min=self.y_min, clip_max=self.y_max)
        zc = _safe_arr(z, fill=0.0, clip_min=-self.z_clip, clip_max=self.z_clip).reshape(-1, 1)
        y = self._pt.inverse_transform(zc).reshape(-1)
        return _safe_arr(y, fill=self.y_min, clip_min=self.y_min, clip_max=self.y_max)


class BoxCoxShiftTransformer:
    """Source: mc-efflux.py BoxCoxShiftTransformer (shift→positive, Box-Cox)."""
    def __init__(self, eps: float = 1e-6, z_clip: float = 80.0, y_clip_abs: float = 1e6, standardize: bool = True) -> None:
        self.eps = float(eps)
        self.z_clip = float(z_clip)
        self.y_clip_abs = float(y_clip_abs)
        self.standardize = bool(standardize)
        self.shift_: float = 0.0
        self._pt: Any = None
        self._ok: bool = False
    def fit(self, y: Any) -> "BoxCoxShiftTransformer":
        y = _safe_arr(y, fill=0.0)
        if len(y) < 3 or not _HAS_PT:
            return self
        mn = float(np.nanmin(y))
        if not np.isfinite(mn):
            mn = 0.0
        self.shift_ = (-mn + self.eps) if mn <= 0.0 else 0.0
        y_pos = np.maximum(y + self.shift_, self.eps)
        try:
            pt = _PowerTransformer(method="box-cox", standardize=self.standardize)
            pt.fit(y_pos.reshape(-1, 1))
            self._pt = pt
            self._ok = True
        except Exception:
            self._ok = False
        return self
    def transform(self, y: Any) -> np.ndarray:
        y = _safe_arr(y, fill=0.0, clip_min=-self.y_clip_abs, clip_max=self.y_clip_abs)
        if not self._ok or self._pt is None:
            return _safe_arr(y, fill=0.0)
        y_pos = np.maximum(y + self.shift_, self.eps)
        z = self._pt.transform(y_pos.reshape(-1, 1)).reshape(-1)
        return _safe_arr(z, fill=0.0, clip_min=-self.z_clip, clip_max=self.z_clip)
    def inverse(self, z: Any) -> np.ndarray:
        z = _safe_arr(z, fill=0.0, clip_min=-self.z_clip, clip_max=self.z_clip)
        if not self._ok or self._pt is None:
            return _safe_arr(z, fill=0.0)
        try:
            y_pos = self._pt.inverse_transform(z.reshape(-1, 1)).reshape(-1)
        except Exception:
            y_pos = np.where(z >= 0.0, self.y_clip_abs + self.shift_, self.eps)
        finite_mask = np.isfinite(y_pos)
        if not np.all(finite_mask):
            finite_z = z[finite_mask]
            z_cut = float(np.nanmedian(finite_z)) if len(finite_z) else 0.0
            y_pos = y_pos.copy()
            y_pos[~finite_mask] = np.where(
                z[~finite_mask] >= z_cut,
                self.y_clip_abs + self.shift_,
                self.eps,
            )
        y_pos = _safe_arr(y_pos, fill=self.eps, clip_min=self.eps, clip_max=self.y_clip_abs + self.shift_)
        y = y_pos - self.shift_
        return _safe_arr(y, fill=0.0, clip_min=-self.y_clip_abs, clip_max=self.y_clip_abs)


def make_transformer(target_transform: str) -> Any:
    """Return an unfitted transformer for the given target_transform spec name."""
    t = str(target_transform).strip().lower()
    if t in ("identity", ""):
        return IdentityTransformer()
    if t == "yeo_johnson":
        return YeoJohnsonTransformer(standardize=True, z_clip=80.0, y_clip_abs=1e6)
    if t == "yeo_johnson_bounded_0_100":
        return YeoJohnsonBoundedTransformer(standardize=True, z_clip=10.0, y_min=0.0, y_max=100.0)
    if t in ("boxcox_shift_or_identity_fallback", "boxcox", "box_cox"):
        return BoxCoxShiftTransformer(eps=1e-6, z_clip=80.0, y_clip_abs=1e6, standardize=True)
    return IdentityTransformer()


# ---------------------------------------------------------------------------
# Graph featurization — matches mc-dropout scripts exactly.
# ---------------------------------------------------------------------------

_RD_DESC_FUNCS = [
    Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA,
    Descriptors.NumHAcceptors, Descriptors.NumHDonors,
    Descriptors.HeavyAtomCount, Descriptors.NumRotatableBonds,
    Descriptors.FractionCSP3, Descriptors.RingCount,
]


def _smiles_to_ecfp(smi: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return np.zeros(FP_DIM, dtype=np.float32)
    gen = rfg.GetMorganGenerator(radius=2, fpSize=FP_DIM, includeChirality=True)
    bv = gen.GetFingerprint(mol)
    arr = np.zeros((FP_DIM,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(bv, arr)
    return arr.astype(np.float32)


def _basic_rdkit_desc(smi: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return np.zeros(RD_DIM, dtype=np.float32)
    return np.array([f(mol) for f in _RD_DESC_FUNCS], dtype=np.float32)


def build_graphs(smiles_list: list[str]) -> dict:
    """Build {smi: PyG Data} with aux tensor for each unique SMILES."""
    graphs: dict = {}
    for smi in _tqdm(smiles_list, desc="Build graphs", leave=False):
        if smi in graphs:
            continue
        data = from_smiles(smi, with_hydrogen=False, kekulize=False)
        data.smi = smi
        fp = _smiles_to_ecfp(smi)
        desc = _basic_rdkit_desc(smi)
        aux = np.concatenate([fp, desc], axis=0)
        data.aux = torch.tensor(aux, dtype=torch.float).unsqueeze(0)
        graphs[smi] = data
    return graphs


def compute_aux_stats(
    graphs: dict, smiles_list: list[str]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute aux normalization stats from train_pool SMILES.

    FP dimensions are not normalized (left as 0/1).
    RDKit descriptor dimensions are normalized by train_pool mean/std.
    Matches compute_global_aux_stats in mc-logd.py.
    """
    if not smiles_list:
        return (
            torch.zeros((1, AUX_DIM), dtype=torch.float),
            torch.ones((1, AUX_DIM), dtype=torch.float),
        )
    tensors = [graphs[smi].aux.squeeze(0).float() for smi in smiles_list if smi in graphs]
    if not tensors:
        return (
            torch.zeros((1, AUX_DIM), dtype=torch.float),
            torch.ones((1, AUX_DIM), dtype=torch.float),
        )
    aux = torch.stack(tensors, dim=0)
    fp_mean = torch.zeros((1, FP_DIM), dtype=torch.float)
    fp_std = torch.ones((1, FP_DIM), dtype=torch.float)
    rd = aux[:, FP_DIM:]
    rd_mean = rd.mean(dim=0, keepdim=True)
    rd_std = torch.clamp(rd.std(dim=0, unbiased=False, keepdim=True), min=1e-3)
    return torch.cat([fp_mean, rd_mean], dim=1), torch.cat([fp_std, rd_std], dim=1)


# ---------------------------------------------------------------------------
# Acquisition helpers
# ---------------------------------------------------------------------------

def _covdrop_greedy_select(
    all_mus_short: "np.ndarray",
    k: int,
    eps: float = 1e-12,
) -> "tuple[list[int], np.ndarray]":
    """Greedy covariance-based batch selection using ensemble prediction deviations.

    Deep Ensemble covdrop: builds epistemic covariance from member prediction
    deviations, then selects k molecules greedily by maximum conditional
    variance (Gram-Schmidt orthogonalisation step).  Method name 'covdrop' is
    preserved for MC-Dropout schema comparability; the covariance source is
    ensemble disagreement, not MC-Dropout stochastic passes.

    Epistemic covariance between molecules i and j:
        K[i,j] = (1/M) * sum_m (mu_m[i] - mean_m) * (mu_m[j] - mean_m)

    Greedy selection maximises K[i,i | S] = K[i,i] - K[i,S] K[S,S]^{-1} K[S,i]
    without forming the full N×N matrix.  Residual vectors e[:, i] are
    maintained such that ||e[:, i]||^2 == K[i,i | S_current].

    Parameters
    ----------
    all_mus_short : np.ndarray, shape (M, N_short)
        Member means for the shortlist molecules, in transformed target space.
    k : int
        Number of molecules to select.  Returns all indices if k >= N_short.
    eps : float
        Guard for near-zero conditional variance (rank deficiency).

    Returns
    -------
    selected_indices : list[int]
        Indices into all_mus_short, ordered by greedy selection.
    cond_var_at_selection : np.ndarray, shape (k,)
        Conditional variance of each selected molecule at selection time.
    """
    M, N = all_mus_short.shape
    if k >= N:
        epi_var = np.mean(
            (all_mus_short - all_mus_short.mean(axis=0)[np.newaxis, :]) ** 2, axis=0
        )
        return list(range(N)), epi_var[:k]

    # Normalised deviation vectors: e[:, i] s.t. dot(e[:, i], e[:, j]) == K[i,j].
    # e[:, i] = (mu_m[i] - mean_m[i]) / sqrt(M)
    pred_mean = all_mus_short.mean(axis=0)  # (N,)
    e = (all_mus_short - pred_mean[np.newaxis, :]) / np.sqrt(float(M))  # (M, N)

    # residuals[:, i] maintained so ||residuals[:, i]||^2 == K[i,i | S_current].
    residuals = e.copy()
    cond_var = np.sum(residuals ** 2, axis=0)  # (N,)

    selected: list[int] = []
    cond_var_at_sel = np.empty(k, dtype=np.float64)
    mask = np.ones(N, dtype=bool)

    for step in range(k):
        best = int(np.argmax(np.where(mask, cond_var, -np.inf)))
        cond_var_at_sel[step] = float(cond_var[best])
        selected.append(best)
        mask[best] = False

        if step == k - 1:
            break

        # Gram-Schmidt: project out the direction of residuals[:, best] from
        # all remaining candidates, updating conditional variances.
        r_best = residuals[:, best]  # (M,)
        norm_sq = float(np.dot(r_best, r_best))
        if norm_sq < eps:
            # Residual collapsed (rank deficiency / M=1 / degenerate pool).
            # Pad remaining slots with unselected candidates in index order.
            remaining = [i for i in range(N) if mask[i]]
            n_extra = k - len(selected)
            for j, idx in enumerate(remaining[:n_extra]):
                cond_var_at_sel[len(selected) + j] = 0.0
            selected.extend(remaining[:n_extra])
            break

        dots = residuals.T @ r_best  # (N,) — dot(residuals[:, i], r_best)
        residuals -= np.outer(r_best, dots / norm_sq)  # rank-1 update, (M, N)
        cond_var = np.sum(residuals ** 2, axis=0)

    return selected, cond_var_at_sel


def _badge_greedy_select(
    weighted_embs: "np.ndarray",
    k: int,
) -> "tuple[list[int], np.ndarray]":
    """Deterministic BADGE-style greedy selection on uncertainty-weighted embeddings.

    badge tests diversity + uncertainty: embeddings are pre-multiplied by
    sqrt(epistemic_var) so directions with high epistemic uncertainty are
    stretched.  Greedy selection then maximises spatial diversity in that
    stretched space.

    Deterministic greedy k-centre initialisation:
      First: argmax ||weighted_emb||^2  (= highest epistemic variance × emb magnitude).
      Each subsequent: argmax min_dist^2 to current selected set.

    Parameters
    ----------
    weighted_embs : np.ndarray, shape (N, D)
        Embeddings pre-multiplied by sqrt(epistemic_var[i]).
    k : int
        Number of molecules to select.

    Returns
    -------
    selected_indices : list[int]
    min_dist_sq_at_selection : np.ndarray, shape (k,)
        ||emb||^2 for the first selection; min dist^2 for subsequent selections.
    """
    N = len(weighted_embs)
    if k >= N:
        norms_sq = np.sum(weighted_embs ** 2, axis=1)
        return list(range(N)), norms_sq[:k].astype(np.float64)

    norms_sq = np.sum(weighted_embs ** 2, axis=1)
    first = int(np.argmax(norms_sq))
    selected = [first]
    dist_at_sel = np.empty(k, dtype=np.float64)
    dist_at_sel[0] = float(norms_sq[first])

    min_dists_sq = np.sum(
        (weighted_embs - weighted_embs[first][np.newaxis, :]) ** 2, axis=1
    )
    min_dists_sq[first] = -np.inf

    for step in range(1, k):
        best = int(np.argmax(min_dists_sq))
        dist_at_sel[step] = float(max(0.0, min_dists_sq[best]))
        selected.append(best)
        if step == k - 1:
            break
        new_dists = np.sum(
            (weighted_embs - weighted_embs[best][np.newaxis, :]) ** 2, axis=1
        )
        min_dists_sq = np.minimum(min_dists_sq, new_dists)
        min_dists_sq[best] = -np.inf

    return selected, dist_at_sel


def _coreset_greedy_select(
    pool_embs: "np.ndarray",
    labeled_embs: "np.ndarray",
    k: int,
    chunk: int = 512,
) -> "tuple[list[int], np.ndarray]":
    """Greedy k-centre core-set selection.

    coreset tests diversity / coverage: each round selects pool molecules that
    best cover the molecular space not yet represented in the labeled set.

    Initialisation: for each pool molecule compute its minimum distance to any
    currently labeled molecule.  Greedily select the pool molecule with the
    maximum min-distance, then update min-distances with the new selection.

    Parameters
    ----------
    pool_embs : np.ndarray, shape (N_pool, D)
    labeled_embs : np.ndarray, shape (N_lab, D)
        Current labeled set embeddings (includes initial + all prior acquisitions).
    k : int
    chunk : int
        Process labeled molecules in chunks of this size to control peak memory.

    Returns
    -------
    selected_indices : list[int]
        Indices into pool_embs, ordered by greedy selection.
    min_dist_sq_at_selection : np.ndarray, shape (k,)
        Min distance^2 to labeled set (+ prior selections in this batch) at selection time.
    """
    N = len(pool_embs)
    if k >= N:
        norms_sq = np.sum(pool_embs ** 2, axis=1)
        return list(range(N)), norms_sq[:k].astype(np.float64)

    # Minimum distance from each pool molecule to the current labeled set.
    if len(labeled_embs) > 0:
        min_dists = np.full(N, np.inf)
        for i in range(0, len(labeled_embs), chunk):
            lab_chunk = labeled_embs[i : i + chunk]  # (c, D)
            d2 = np.sum(
                (pool_embs[:, np.newaxis, :] - lab_chunk[np.newaxis, :, :]) ** 2,
                axis=2,
            ).min(axis=1)  # (N,)
            min_dists = np.minimum(min_dists, d2)
    else:
        min_dists = np.sum(pool_embs ** 2, axis=1).astype(np.float64)

    selected: list[int] = []
    dist_at_sel = np.empty(k, dtype=np.float64)

    for step in range(k):
        best = int(np.argmax(min_dists))
        dist_at_sel[step] = float(max(0.0, min_dists[best]))
        selected.append(best)
        if step == k - 1:
            break
        new_dists = np.sum(
            (pool_embs - pool_embs[best][np.newaxis, :]) ** 2, axis=1
        )
        min_dists = np.minimum(min_dists, new_dists)
        min_dists[best] = -np.inf

    return selected, dist_at_sel


def _embed_ensemble(
    members: "list",
    loader: "Any",
    device: str,
) -> "np.ndarray":
    """Extract mean graph-level embeddings across all ensemble members.

    Calls embed_member_deterministic (eval() + no_grad) for each member and
    returns the element-wise mean, shape (N, hidden_dim).  Dropout INACTIVE.
    """
    all_embs = [embed_member_deterministic(model, loader, device) for model, _ in members]
    return np.mean(np.stack(all_embs, axis=0), axis=0)  # (M, N, D) -> (N, D)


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
    except Exception:
        pass


def _resolve_device(dev: str) -> str:
    d = str(dev).strip().lower()
    if d == "cpu":
        return "cpu"
    if d == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _git_commit() -> str:
    try:
        import subprocess
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(_SCRIPT_DIR.parent.parent),
            capture_output=True, text=True, check=False,
        )
        return res.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Active learning loop — one (seed, endpoint, method) combination
# ---------------------------------------------------------------------------

def run_al_for_method(
    *,
    seed: int,
    endpoint_spec: Any,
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
    M = int(cfg["ensemble_size"])
    member_seeds_list = list(member_seeds_for_experiment(seed, M))
    backend_meta = ensemble_backend_metadata(seed, M, member_seeds_list)

    # ── Split data ──────────────────────────────────────────────────────────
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

    # ── Output dirs ─────────────────────────────────────────────────────────
    pred_dir = os.path.join(out_root, "outputs_predictions", split_mode, f"seed{seed}", endpoint, method)
    acq_dir = os.path.join(out_root, "outputs_acquisition", split_mode, f"seed{seed}", endpoint, method)
    metrics_dir = os.path.join(out_root, "outputs", split_mode, f"seed{seed}", endpoint, method)
    meta_dir = os.path.join(out_root, "metadata", split_mode, f"seed{seed}", endpoint, method)
    for d in (pred_dir, acq_dir, metrics_dir, meta_dir):
        os.makedirs(d, exist_ok=True)

    # ── Graph helpers ────────────────────────────────────────────────────────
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

    val_list = [clone_with_y(smi, float(y)) for smi, y in zip(val_smiles, y_val_raw)]
    test_list = [clone_with_y(smi, float(y)) for smi, y in zip(test_smiles, y_test_raw)]
    val_loader = make_loader(val_list, cfg["batch_size_eval"], False, device, workers=0)
    test_loader = make_loader(test_list, cfg["batch_size_eval"], False, device, workers=0)

    # ── Backend-independent random RNG (matches MC-Dropout formula) ──────────
    # base_seed = seed * 100000 + 17 so rng matches MC-Dropout run_active_learning.
    base_seed = int(seed) * 100000 + 17
    rng = np.random.default_rng(base_seed + 9000)

    # ── Save round-0 initial labeled CSV ────────────────────────────────────
    pd.DataFrame({
        "seed": [int(seed)] * len(labeled_smiles),
        "endpoint": [endpoint] * len(labeled_smiles),
        "method": [method] * len(labeled_smiles),
        "backend": ["deep_ensemble"] * len(labeled_smiles),
        "round": [0] * len(labeled_smiles),
        "selection_rank": np.arange(len(labeled_smiles), dtype=np.int64),
        "smiles": labeled_smiles,
        "y_true": np.asarray(labeled_labels_raw, dtype=np.float64),
        "ensemble_size": [M] * len(labeled_smiles),
        "member_seeds": [str(member_seeds_list)] * len(labeled_smiles),
        "mc_passes_acq": [0] * len(labeled_smiles),
        "mc_passes_eval": [0] * len(labeled_smiles),
    }).to_csv(os.path.join(acq_dir, "round0_initial_labeled.csv"), index=False)

    # ── Build M fresh ensemble members ───────────────────────────────────────
    members = build_ensemble_members(cfg, device, seed)   # [(model, member_seed), ...]
    member_scalers = make_member_scalers(M, device)

    def _member_train_loader(member_seed_val: int, round_idx: int) -> Any:
        tr = [clone_with_y(smi, y) for smi, y in zip(labeled_smiles, labeled_labels_raw)]
        gen = torch.Generator()
        gen.manual_seed(int(member_seed_val) + int(round_idx) * 7919 + 3)
        return make_loader(tr, cfg["batch_size_train"], True, device, workers=0, generator=gen)

    # ── Round 0: initial training ────────────────────────────────────────────
    _round_t0: list[float] = [time.time()]  # mutable so eval_and_save closure can read it
    n0 = epochs_for_round(len(labeled_smiles), cfg, is_initial=True)
    p0 = int(cfg["patience"])
    for mi, (model, ms) in enumerate(members):
        set_member_seeds(ms)
        tl = _member_train_loader(ms, 0)
        opt = make_member_optimizer(model, cfg)
        trained = train_member(
            model, tl, val_loader, opt, device,
            num_epochs=n0, patience=p0,
            desc=f"{endpoint}|m{mi}|s{seed}|init",
            grad_clip=float(cfg.get("grad_clip", 1.0)),
            scaler=member_scalers[mi],
        )
        members[mi] = (trained, ms)

    # ── Calibrate (round 0) ──────────────────────────────────────────────────
    agg_val, _, _ = predict_ensemble(members, val_loader, device)
    calibrator = calibrate_on_validation(
        y_val_raw=y_val_raw,
        mean_val=agg_val["pred_mean_t"],
        total_var_val=agg_val["total_var"],
        transformer=transformer,
        target_coverage=float(cfg.get("target_coverage", 0.95)),
        max_bins=int(cfg.get("calib_bins", 4)),
        min_bin=int(cfg.get("calib_min_bin", 12)),
        c_lo=float(cfg.get("c_lo", 1e-3)),
        c_hi=float(cfg.get("c_hi", 32.0)),
        calib_val_margin=float(cfg.get("calib_val_margin", 0.0)),
        calibration_mode=str(endpoint_spec.calibration),
        calib_safety_mult=float(cfg.get("calib_safety_mult", 1.0)),
    )
    print(
        f"[{endpoint}|{method}|s{seed}|r0] calib mode={calibrator.get('mode')} "
        f"bins={calibrator.get('num_bins', 0)}",
        flush=True,
    )

    # ── Evaluation helper (used every round) ─────────────────────────────────
    results: list[dict[str, Any]] = []

    def eval_and_save(
        round_idx: int,
        labeled_count: int,
        trained_this_round: int = 0,
        inf_passes_acq: int = 0,
    ) -> dict[str, Any]:
        agg_test, _, _ = predict_ensemble(members, test_loader, device)
        lower_t, upper_t, interval_var_t = apply_calibrator_bounds(
            agg_test["pred_mean_t"], agg_test["total_var"], calibrator
        )
        point = inverse_point(agg_test["pred_mean_t"], transformer, prospective_fit)
        y_pred = np.nan_to_num(point, nan=0.0, posinf=0.0, neginf=0.0)
        lower = np.nan_to_num(transformer.inverse(lower_t), nan=0.0, posinf=0.0, neginf=0.0)
        upper = np.nan_to_num(transformer.inverse(upper_t), nan=0.0, posinf=0.0, neginf=0.0)
        lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)
        covered = ((y_test_raw >= lower) & (y_test_raw <= upper)).astype(np.int64)
        n = len(test_smiles)
        rec = build_prediction_record(
            aggregated=agg_test,
            meta=backend_meta,
            n=n,
            seed=seed,
            endpoint=endpoint,
            method=method,
            round_idx=round_idx,
            labeled_count=labeled_count,
            test_idx=test_idx_arr,
            smiles=test_smiles,
            y_true=y_test_raw,
            y_true_t=y_test_t,
            y_pred=y_pred,
            lower_t=lower_t,
            upper_t=upper_t,
            lower=lower,
            upper=upper,
            interval_var_t=interval_var_t,
            covered=covered,
            calibration_mode=str(calibrator.get("mode", "")),
        )
        pd.DataFrame(rec).to_csv(
            os.path.join(pred_dir, f"round{round_idx}_test_predictions.csv"), index=False
        )
        met = compute_metrics(
            y_true=y_test_raw, y_pred=y_pred, lower=lower, upper=upper,
            pred_mean_t=agg_test["pred_mean_t"], total_var=agg_test["total_var"],
            y_true_t=y_test_t,
            target_coverage=float(cfg.get("target_coverage", 0.95)),
        )
        met.update({"round": round_idx, "labeled": labeled_count})
        print(
            f"[{endpoint}|{method}|s{seed}|r{round_idx}] "
            + "  ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in sorted(met.items())
            ),
            flush=True,
        )
        round_wall_time_sec = time.time() - _round_t0[0]
        run_meta: dict[str, Any] = {
            **backend_meta,
            "seed": int(seed),
            "endpoint": endpoint,
            "method": method,
            "round": int(round_idx),
            "labeled": int(labeled_count),
            "round_wall_time_sec": round_wall_time_sec,
            "trained_models_this_round": int(trained_this_round),
            "inference_passes_eval": int(M),
            "inference_passes_acq": int(inf_passes_acq),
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
            "calibration_bins": int(calibrator.get("num_bins", 0)),
            "min_calibration_bin": int(cfg.get("calib_min_bin", 12)),
            "model_hyperparameters": {
                "hidden_dim": cfg["hidden_dim"], "gnn_layers": cfg["gnn_layers"],
                "dropout": cfg["dropout"], "heteroscedastic": cfg["heteroscedastic"],
            },
            "optimizer_hyperparameters": {
                "optimizer": cfg.get("optimizer", "adamw"), "lr": cfg["lr"],
                "weight_decay": cfg["weight_decay"], "grad_clip": cfg.get("grad_clip", 1.0),
            },
            "training_hyperparameters": {
                "epochs_initial": cfg["epochs_initial"], "epochs_finetune": cfg["epochs_finetune"],
                "patience": cfg["patience"], "batch_size_train": cfg["batch_size_train"],
            },
            "warm_start_or_cold_start": "warm_start",
            "warm_start_scope": "per_member_independent",
            "dataset": split_meta.get("dataset", "OpenADMET ExpansionRx"),
            "device": device,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version_if_available": (torch.version.cuda or "") if torch.cuda.is_available() else "",
            "torch_version_if_available": str(torch.__version__),
            "python_version_if_available": sys.version,
            "git_commit_if_available": git_commit,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(os.path.join(meta_dir, f"round{round_idx}_run_meta.json"), "w", encoding="utf-8") as fh:
            json.dump(run_meta, fh, indent=2, sort_keys=True)
            fh.write("\n")
        return met

    results.append(eval_and_save(
        round_idx=0,
        labeled_count=len(labeled_smiles),
        trained_this_round=M,
        inf_passes_acq=0,
    ))

    # ── AL rounds ────────────────────────────────────────────────────────────
    round_num = 0
    max_rounds = int(cfg["max_rounds"])
    acq_size = int(cfg["acq_size"])
    shortlist_mult = int(cfg.get("shortlist_multiplier", 10))
    ft_pat = finetune_patience(cfg)

    while pool_smiles_all and round_num < max_rounds:
        round_num += 1
        _round_t0[0] = time.time()
        k = min(acq_size, len(pool_smiles_all))

        # ── Score unlabeled pool and select batch ────────────────────────────
        _inf_passes_acq: int = 0  # forward passes used for pool scoring this round
        pool_noiseaware_score: "np.ndarray | None" = None
        pool_covdrop_cond_var: "np.ndarray | None" = None
        pool_covdrop_shortlist_rank: "np.ndarray | None" = None
        pool_covdrop_shortlist_size: "int | None" = None
        pool_badge_min_dist_sq: "np.ndarray | None" = None
        pool_coreset_min_dist_sq: "np.ndarray | None" = None

        if method == "random":
            _inf_passes_acq = 0
            idx_rel = rng.permutation(len(pool_smiles_all))[:k].tolist()
            pool_epistemic = np.zeros(len(pool_smiles_all), dtype=np.float64)
            pool_aleatoric = np.zeros(len(pool_smiles_all), dtype=np.float64)
            pool_total_var = np.zeros(len(pool_smiles_all), dtype=np.float64)
            pool_mi = np.zeros(len(pool_smiles_all), dtype=np.float64)

        elif method == "epistemic":
            _inf_passes_acq = M
            pool_list = [clone_no_y(smi) for smi in pool_smiles_all]
            pool_loader = make_loader(pool_list, cfg["batch_size_eval"], False, device, workers=0)
            agg_pool, _, _ = predict_ensemble(members, pool_loader, device)
            pool_epistemic = agg_pool["epistemic_var"]
            pool_aleatoric = agg_pool["aleatoric_var"]
            pool_total_var = agg_pool["total_var"]
            pool_mi = agg_pool["mutual_info"]
            # Shortlist top m by epistemic variance; select top k from shortlist.
            # Deterministic inference: shortlist refinement == shortlist selection.
            m_short = min(len(pool_smiles_all), k * shortlist_mult)
            idx_short = np.argsort(-pool_epistemic)[:m_short]
            scores_short = pool_epistemic[idx_short]
            idx_in_short = np.argsort(-scores_short)[:k]
            idx_rel = [int(idx_short[i]) for i in idx_in_short]

        elif method == "noiseaware":
            _inf_passes_acq = M
            pool_list = [clone_no_y(smi) for smi in pool_smiles_all]
            pool_loader = make_loader(pool_list, cfg["batch_size_eval"], False, device, workers=0)
            agg_pool, _, _ = predict_ensemble(members, pool_loader, device)
            pool_epistemic = agg_pool["epistemic_var"]
            pool_aleatoric = agg_pool["aleatoric_var"]
            pool_total_var = agg_pool["total_var"]
            pool_mi = agg_pool["mutual_info"]
            # Score: epistemic_var / max(aleatoric_var, eps) — selects high
            # epistemic relative to aleatoric (noise-aware acquisition).
            _eps = float(cfg.get("noiseaware_eps", 1e-8))
            pool_noiseaware_score = pool_epistemic / np.maximum(pool_aleatoric, _eps)
            m_short = min(len(pool_smiles_all), k * shortlist_mult)
            idx_short = np.argsort(-pool_noiseaware_score)[:m_short]
            scores_short = pool_noiseaware_score[idx_short]
            idx_in_short = np.argsort(-scores_short)[:k]
            idx_rel = [int(idx_short[i]) for i in idx_in_short]

        elif method == "covdrop":
            _inf_passes_acq = M
            pool_list = [clone_no_y(smi) for smi in pool_smiles_all]
            pool_loader = make_loader(pool_list, cfg["batch_size_eval"], False, device, workers=0)
            agg_pool, all_mus_pool, _ = predict_ensemble(members, pool_loader, device)
            pool_epistemic = agg_pool["epistemic_var"]
            pool_aleatoric = agg_pool["aleatoric_var"]
            pool_total_var = agg_pool["total_var"]
            pool_mi = agg_pool["mutual_info"]
            # Step 1: shortlist by epistemic variance.
            m_short = min(len(pool_smiles_all), k * shortlist_mult)
            idx_short = np.argsort(-pool_epistemic)[:m_short]
            # Step 2: build (M, m_short) member-mean matrix for shortlist.
            all_mus_mat = np.stack(
                [mu[idx_short] for mu in all_mus_pool], axis=0
            )  # (M, m_short)
            # Step 3: greedy conditional-variance selection.
            short_sel, cond_var_at_sel = _covdrop_greedy_select(all_mus_mat, k)
            idx_rel = [int(idx_short[si]) for si in short_sel]
            # Covdrop acquisition metadata (per selected molecule, not per pool).
            pool_covdrop_cond_var = cond_var_at_sel  # shape (k,)
            pool_covdrop_shortlist_rank = np.array(short_sel, dtype=np.int64)  # rank in shortlist
            pool_covdrop_shortlist_size = int(m_short)

        elif method == "batchbald":
            _inf_passes_acq = M
            pool_list = [clone_no_y(smi) for smi in pool_smiles_all]
            pool_loader = make_loader(pool_list, cfg["batch_size_eval"], False, device, workers=0)
            agg_pool, all_mus_pool, _ = predict_ensemble(members, pool_loader, device)
            pool_epistemic = agg_pool["epistemic_var"]
            pool_aleatoric = agg_pool["aleatoric_var"]
            pool_total_var = agg_pool["total_var"]
            pool_mi = agg_pool["mutual_info"]
            # Step 1: shortlist by epistemic variance.
            m_short = min(len(pool_smiles_all), k * shortlist_mult)
            idx_short = np.argsort(-pool_epistemic)[:m_short]
            # Step 2: build (M, m_short) member-mean matrix for shortlist.
            all_mus_mat = np.stack(
                [mu[idx_short] for mu in all_mus_pool], axis=0
            )  # (M, m_short)
            # Step 3: normalize member means by sqrt(aleatoric_var) — BatchBALD
            # approximation: normalising epistemic deviations by aleatoric noise
            # makes the greedy conditional-variance selection maximise joint
            # mutual information rather than raw epistemic variance.
            _bald_eps = float(cfg.get("batchbald_eps", 1e-8))
            aleatoric_short = pool_aleatoric[idx_short]  # (m_short,)
            aleatoric_std_short = np.sqrt(np.maximum(aleatoric_short, _bald_eps))
            all_mus_norm = all_mus_mat / aleatoric_std_short[np.newaxis, :]  # (M, m_short)
            # Step 4: greedy conditional-variance selection on noise-normalised deviations.
            short_sel, cond_var_at_sel = _covdrop_greedy_select(all_mus_norm, k)
            idx_rel = [int(idx_short[si]) for si in short_sel]
            # Reuse covdrop acquisition metadata variables (same schema).
            pool_covdrop_cond_var = cond_var_at_sel  # shape (k,), noise-normalised space
            pool_covdrop_shortlist_rank = np.array(short_sel, dtype=np.int64)
            pool_covdrop_shortlist_size = int(m_short)

        elif method == "badge":
            # badge: diversity + uncertainty.  Uses graph embeddings weighted by
            # sqrt(epistemic_var); greedy k-centre in that stretched space selects
            # molecules that are both uncertain and spatially diverse.
            # 2*M passes: M for uncertainty, M for embeddings.
            _inf_passes_acq = 2 * M
            pool_list = [clone_no_y(smi) for smi in pool_smiles_all]
            pool_loader = make_loader(pool_list, cfg["batch_size_eval"], False, device, workers=0)
            agg_pool, _, _ = predict_ensemble(members, pool_loader, device)
            pool_epistemic = agg_pool["epistemic_var"]
            pool_aleatoric = agg_pool["aleatoric_var"]
            pool_total_var = agg_pool["total_var"]
            pool_mi = agg_pool["mutual_info"]
            # Extract mean embeddings; weight by sqrt(epistemic_var).
            mean_emb_pool = _embed_ensemble(members, pool_loader, device)  # (N, D)
            sqrt_epi = np.sqrt(np.maximum(pool_epistemic, 0.0))[:, np.newaxis]  # (N, 1)
            weighted_embs = mean_emb_pool * sqrt_epi  # (N, D)
            badge_sel, badge_dist_sq = _badge_greedy_select(weighted_embs, k)
            idx_rel = [int(i) for i in badge_sel]
            pool_badge_min_dist_sq = badge_dist_sq  # shape (k,)

        elif method == "coreset":
            # coreset: pure diversity / coverage.  Greedy k-centre in the mean
            # embedding space relative to the current labeled set.  Does not use
            # uncertainty scores for selection; uncertainty metadata saved for
            # schema compatibility and offline analysis.
            # 2*M passes: M for uncertainty (schema compat), M for pool embeddings.
            _inf_passes_acq = 2 * M
            pool_list = [clone_no_y(smi) for smi in pool_smiles_all]
            pool_loader = make_loader(pool_list, cfg["batch_size_eval"], False, device, workers=0)
            agg_pool, _, _ = predict_ensemble(members, pool_loader, device)
            pool_epistemic = agg_pool["epistemic_var"]
            pool_aleatoric = agg_pool["aleatoric_var"]
            pool_total_var = agg_pool["total_var"]
            pool_mi = agg_pool["mutual_info"]
            # Extract mean pool embeddings.
            mean_emb_pool = _embed_ensemble(members, pool_loader, device)  # (N_pool, D)
            # Extract mean labeled embeddings (initial + all acquired so far).
            lab_list = [clone_no_y(smi) for smi in labeled_smiles]
            lab_loader = make_loader(lab_list, cfg["batch_size_eval"], False, device, workers=0)
            mean_emb_lab = _embed_ensemble(members, lab_loader, device)  # (N_lab, D)
            coreset_sel, coreset_dist_sq = _coreset_greedy_select(
                mean_emb_pool, mean_emb_lab, k
            )
            idx_rel = [int(i) for i in coreset_sel]
            pool_coreset_min_dist_sq = coreset_dist_sq  # shape (k,)

        else:
            raise ValueError(
                f"Method '{method}' not supported. "
                "Supported: random, epistemic, noiseaware, covdrop, batchbald, badge, coreset."
            )

        new_smiles = [pool_smiles_all[i] for i in idx_rel]
        new_labels_raw = [pool_label_map[smi] for smi in new_smiles]
        new_pool_idx = [pool_idx_map.get(smi, -1) for smi in new_smiles]
        idx_arr = np.array(idx_rel, dtype=int)

        # ── Save acquisition CSV ─────────────────────────────────────────────
        _acq_data: dict[str, Any] = {
            "seed": [int(seed)] * k,
            "endpoint": [endpoint] * k,
            "method": [method] * k,
            "backend": ["deep_ensemble"] * k,
            "round": [int(round_num)] * k,
            "selection_rank": np.arange(k, dtype=np.int64),
            "pool_idx": new_pool_idx,
            "smiles": new_smiles,
            "true_label": np.asarray(new_labels_raw, dtype=np.float64),
            "epistemic_var": pool_epistemic[idx_arr],
            "aleatoric_var": pool_aleatoric[idx_arr],
            "total_var": pool_total_var[idx_arr],
            "mutual_info": pool_mi[idx_arr],
            "ensemble_size": [M] * k,
            "member_seeds": [str(member_seeds_list)] * k,
            "mc_passes_acq": [0] * k,
            "mc_passes_eval": [0] * k,
        }
        if pool_noiseaware_score is not None:
            _acq_data["noiseaware_score"] = pool_noiseaware_score[idx_arr]
        if pool_covdrop_cond_var is not None:
            _acq_data["conditional_variance"] = pool_covdrop_cond_var
            _acq_data["shortlist_rank"] = pool_covdrop_shortlist_rank
            _acq_data["shortlist_size"] = [pool_covdrop_shortlist_size] * k
            _acq_data["shortlist_multiplier"] = [shortlist_mult] * k
            _acq_data["selected_by_covariance_greedy"] = [True] * k
        if pool_badge_min_dist_sq is not None:
            _acq_data["badge_min_dist_sq"] = pool_badge_min_dist_sq
        if pool_coreset_min_dist_sq is not None:
            _acq_data["coreset_min_dist_sq"] = pool_coreset_min_dist_sq
        pd.DataFrame(_acq_data).to_csv(
            os.path.join(acq_dir, f"round{round_num}_selected.csv"), index=False
        )

        # ── Update labeled / unlabeled sets ──────────────────────────────────
        selected_set = set(new_smiles)
        pool_smiles_all = [s for s in pool_smiles_all if s not in selected_set]
        labeled_smiles.extend(new_smiles)
        labeled_labels_raw.extend(new_labels_raw)

        # ── Fine-tune all members (warm-start per member) ────────────────────
        n_ft = epochs_for_round(len(labeled_smiles), cfg, is_initial=False)
        for mi, (model, ms) in enumerate(members):
            tl = _member_train_loader(ms, round_num)
            opt = make_member_optimizer(model, cfg)
            trained = train_member(
                model, tl, val_loader, opt, device,
                num_epochs=n_ft, patience=ft_pat,
                desc=f"{endpoint}|m{mi}|s{seed}|r{round_num}",
                grad_clip=float(cfg.get("grad_clip", 1.0)),
                scaler=member_scalers[mi],
            )
            members[mi] = (trained, ms)

        # ── Recalibrate on validation ────────────────────────────────────────
        agg_val, _, _ = predict_ensemble(members, val_loader, device)
        calibrator = calibrate_on_validation(
            y_val_raw=y_val_raw,
            mean_val=agg_val["pred_mean_t"],
            total_var_val=agg_val["total_var"],
            transformer=transformer,
            target_coverage=float(cfg.get("target_coverage", 0.95)),
            max_bins=int(cfg.get("calib_bins", 4)),
            min_bin=int(cfg.get("calib_min_bin", 12)),
            c_lo=float(cfg.get("c_lo", 1e-3)),
            c_hi=float(cfg.get("c_hi", 32.0)),
            calib_val_margin=float(cfg.get("calib_val_margin", 0.0)),
            calibration_mode=str(endpoint_spec.calibration),
            calib_safety_mult=float(cfg.get("calib_safety_mult", 1.0)),
        )
        print(
            f"[{endpoint}|{method}|s{seed}|r{round_num}] calib mode={calibrator.get('mode')} "
            f"bins={calibrator.get('num_bins', 0)}",
            flush=True,
        )

        results.append(eval_and_save(
            round_idx=round_num,
            labeled_count=len(labeled_smiles),
            trained_this_round=M,
            inf_passes_acq=_inf_passes_acq,
        ))

        if not pool_smiles_all:
            break
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# CLI and main driver
# ---------------------------------------------------------------------------

def _parse_args() -> Any:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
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
    ap.add_argument("--ensemble_size", type=int, default=None,
                    help="Override ensemble size (number of members M).")
    ap.add_argument("--acq_methods", default="random,epistemic,noiseaware,covdrop,batchbald,badge,coreset",
                    help="Comma-separated acquisition methods (random, epistemic, noiseaware, covdrop, batchbald, badge, coreset).")
    ap.add_argument("--max_rounds", type=int, default=None,
                    help="Override maximum AL rounds.")
    ap.add_argument("--shortlist_multiplier", type=int, default=None)
    ap.add_argument("--out_root", default=DEEP_ENSEMBLE_FINAL_ROOT,
                    help="Deep Ensemble output root directory.")
    ap.add_argument("--split_root", default=FINAL_SPLIT_ROOT,
                    help="Shared immutable split artifact root directory.")
    ap.add_argument("--no_uncert_hist", action="store_true",
                    help="Disable uncertainty histogram plots.")
    args = ap.parse_args()
    if args.prospective_targets and args.transform_fit_scope != "initial_labeled":
        ap.error("--prospective_targets needs --transform_fit_scope initial_labeled")
    return args


def main() -> None:
    """Parse CLI arguments and run the Deep Ensemble active-learning loop."""

    t0 = time.time()
    args = _parse_args()
    device = _resolve_device(args.device)
    _set_torch_determinism()

    cfg = ensemble_accuracy_config(mode=args.mode)
    if args.ensemble_size is not None:
        cfg["ensemble_size"] = int(args.ensemble_size)
    if args.max_rounds is not None:
        cfg["max_rounds"] = int(args.max_rounds)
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

    print(
        f"[deep_ensemble] mode={args.mode} device={device} "
        f"seeds={seeds} endpoints={[s.label for s in endpoint_specs]} "
        f"methods={acq_methods} M={cfg['ensemble_size']} "
        f"max_rounds={cfg['max_rounds']} split_root={split_root} out_root={out_root}",
        flush=True,
    )
    os.makedirs(out_root, exist_ok=True)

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

            # All SMILES for this endpoint/seed (deduplicated, order preserved).
            all_smiles = list(dict.fromkeys(
                list(train_pool_df["smiles"].values)
                + list(artifacts["validation"]["smiles"].values)
                + list(artifacts["test"]["smiles"].values)
            ))
            graphs = build_graphs(all_smiles)

            # Aux stats from the full train_pool (initial + unlabeled pool).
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

            all_results.setdefault(endpoint, {})
            for method in _tqdm(acq_methods, desc="Methods", leave=False):
                print(
                    f"\n[deep_ensemble] seed={seed} endpoint={endpoint} method={method}",
                    flush=True,
                )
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

    # ── Per-method summary (mean ± std across seeds) ─────────────────────────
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

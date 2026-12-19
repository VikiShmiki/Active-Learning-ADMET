#!/usr/bin/env python3
"""Random Forest active-learning backend (third uncertainty backend).

Purpose
-------
The existing ``run_fixed_data_rf.py`` fits one Random Forest on the *final*
labeled set of the random-acquisition trajectory. That is a predictor-
competitiveness check only: it cannot answer whether the observed acquisition
effects depend on the predictor, because the RF never drives acquisition.

This module runs the full pool-based active-learning loop with a Random Forest
as both predictor *and* uncertainty source, round by round, on the same locked
split artifacts, the same seeds, the same batch size, and the same
validation-only conformal calibration as the two GNN backends. It therefore
answers the reviewer question directly: are the per-endpoint acquisition
effects a property of the acquisition rule, or of the heteroscedastic GNN?

Uncertainty decomposition
-------------------------
``epistemic_var``
    Variance across the per-tree predictions. This is the direct analogue of
    Deep Ensemble member disagreement, with M = ``n_estimators`` instead of 5.
``aleatoric_var``
    A Random Forest has no noise head. Three estimators are provided:

    ``oob_residual_rf`` (default)
        A second forest fitted on out-of-bag squared residuals. This is the
        closest analogue of the GNN's ``log_var`` head: a separate estimator
        for input-dependent noise, fitted without using the target of the
        point being predicted.
    ``leaf_variance``
        Mean over trees of the within-leaf training-label variance. Note this
        degenerates to ~0 under the locked ``min_samples_leaf=1``, which makes
        ``noiseaware`` ill-defined; use only with a larger leaf size.
    ``constant``
        A single global out-of-bag residual variance. Homoscedastic control.

``total_var = epistemic_var + aleatoric_var`` and
``mutual_info = 0.5 * log1p(epistemic / max(aleatoric, eps))``, using the same
formulae as the MC-Dropout backend so that every schema column keeps its
meaning across backends.

Deliberate differences from the GNN backends, all reportable
------------------------------------------------------------
1.  No warm start. The forest is refitted from scratch each round, which
    removes the warm-start confound present in both GNN backends.
2.  No cheap screening pass. The MC-Dropout backend screens the pool at T = 8
    and refines only a shortlist at T = 96; the forest scores the whole pool
    exactly once, so ``epistemic``, ``noiseaware`` and ``coreset`` rank the
    entire pool. A shortlist is still applied to ``covdrop``, ``batchbald``
    and ``badge`` (mirroring MC-Dropout), but it is built from exact scores
    rather than a noisy screen.
3.  Acquisition CSVs record the scores that actually drove the selection. The
    MC-Dropout backend logs its T = 8 screen values instead, which corrupts
    downstream actionability diagnostics.
4.  ``covdrop``/``batchbald`` operate on an ``n_estimators``-row deviation
    matrix, so the covariance has rank ~``n_estimators - 1``. A 48-molecule
    batch is therefore selected from genuinely 48 independent covariance
    directions, unlike the 5-member Deep Ensemble whose rank bound is 4.
5.  ``badge``/``coreset`` diversity is measured in the standardized input
    feature space (ECFP4 bits plus z-scored descriptors), because a forest has
    no learned embedding. This is an input-space diversity variant and is NOT
    BADGE's gradient embedding; it must be described as such.

Calibration is fitted on validation data only, via the shared, torch-free
``ensemble_calibration`` module, with the endpoint's locked calibration mode.
The uncalibrated coverage of the raw tree variance is additionally recorded per
round, so that tree-variance calibration is measured rather than assumed.

Test data are never used for fitting, preprocessing, acquisition, calibration,
model selection, or run filtering.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

try:
    from sklearn.preprocessing import PowerTransformer as _PowerTransformer
    _HAS_PT = True
except Exception:  # pragma: no cover - sklearn always provides this in-container
    _PowerTransformer = None
    _HAS_PT = False

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_ROOT = os.path.dirname(_HERE)
for _sub in ("shared", "ensemble"):
    _path = os.path.join(_CODE_ROOT, _sub)
    if _path not in sys.path:
        sys.path.insert(0, _path)

from ensemble_calibration import (  # noqa: E402
    apply_calibrator_bounds,
    calibrate_on_validation,
    compute_metrics,
)
from final_protocol import (  # noqa: E402
    DEFAULT_ACQ_SIZE,
    DEFAULT_MAX_ROUNDS,
    DEFAULT_TARGET_COVERAGE,
    ENDPOINT_SPECS,
    FP_BITS,
    FP_RADIUS,
    MAX_CONFORMAL_BINS,
    MIN_CONFORMAL_BIN_SIZE,
    SHORTLIST_MULTIPLIER,
)
from shared_splits import load_split_artifacts  # noqa: E402


# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

PAPER_ENDPOINTS = [
    "LogD", "KSOL", "HLM CLint", "MLM CLint", "Caco-2 Papp A->B",
    "Caco-2 Permeability Efflux", "MPPB", "MBPB",
]
DEFAULT_SEEDS = list(range(10))
DEFAULT_METHODS = [
    "random", "epistemic", "noiseaware", "covdrop", "batchbald",
    "badge", "coreset", "coreset_weighted",
]
# Methods whose candidate set is restricted to a top-epistemic shortlist,
# mirroring the MC-Dropout backend. Built from exact scores, not a screen.
SHORTLIST_METHODS = {"covdrop", "batchbald", "badge"}

BACKEND_NAME = "random_forest"
UNCERTAINTY_BACKEND = "rf_tree_variance"

RF_PARAMS: dict[str, Any] = {
    "max_features": "sqrt",
    "min_samples_leaf": 1,
    "bootstrap": True,
    "criterion": "squared_error",
}

_RD_DESC_FUNCS = [
    Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA,
    Descriptors.NumHAcceptors, Descriptors.NumHDonors,
    Descriptors.HeavyAtomCount, Descriptors.NumRotatableBonds,
    Descriptors.FractionCSP3, Descriptors.RingCount,
]
N_DESC = len(_RD_DESC_FUNCS)


# ---------------------------------------------------------------------------
# Target transformer classes
#
# Duplicated verbatim from code/ensemble/run_active_learning.py, which itself
# duplicates code/mc_dropout/mc_predict.py. Kept as a copy on purpose: the
# originals live inside torch-importing modules, and factoring them out would
# touch locked protocol code. Any edit here is protocol drift.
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
    """Source: mc-mbpb.py YeoJohnsonTransformer (bounded 0-100 variant)."""

    def __init__(
        self,
        standardize: bool = True,
        z_clip: float = 10.0,
        y_min: float = 0.0,
        y_max: float = 100.0,
    ) -> None:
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
    """Source: mc-efflux.py BoxCoxShiftTransformer (shift->positive, Box-Cox)."""

    def __init__(
        self,
        eps: float = 1e-6,
        z_clip: float = 80.0,
        y_clip_abs: float = 1e6,
        standardize: bool = True,
    ) -> None:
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
        y_pos = _safe_arr(
            y_pos, fill=self.eps, clip_min=self.eps, clip_max=self.y_clip_abs + self.shift_
        )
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


def transform_lambda(transformer: Any) -> float | None:
    """Return the fitted power-transform lambda, or None when not applicable.

    Reviewers asked for the transform parameters; the GNN runs never recorded
    them. Every RF run writes this into its round metadata.
    """
    pt = getattr(transformer, "_pt", None)
    if pt is None:
        return None
    lam = getattr(pt, "lambdas_", None)
    if lam is None:
        return None
    arr = np.asarray(lam, dtype=np.float64).reshape(-1)
    return float(arr[0]) if arr.size else None


# ---------------------------------------------------------------------------
# Featurization: ECFP4 (2048 bits, r=2, chirality) + 9 RDKit descriptors
# Identical feature definition to the GNN auxiliary vector and to
# run_fixed_data_rf.py, so RF and GNN see the same molecular information.
# ---------------------------------------------------------------------------

def molecule_features(smiles: str, generator: Any) -> np.ndarray:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smiles!r}")
    fp = generator.GetFingerprintAsNumPy(mol).astype(np.float32, copy=False)
    desc = np.asarray([func(mol) for func in _RD_DESC_FUNCS], dtype=np.float32)
    desc[~np.isfinite(desc)] = np.nan
    return np.concatenate([fp, desc])


def feature_matrix(smiles: Any, cache: dict[str, np.ndarray], generator: Any) -> np.ndarray:
    rows = []
    for smi in smiles:
        key = str(smi)
        if key not in cache:
            cache[key] = molecule_features(key, generator)
        rows.append(cache[key])
    if not rows:
        return np.zeros((0, FP_BITS + N_DESC), dtype=np.float32)
    return np.stack(rows).astype(np.float32, copy=False)


def diversity_space(x: np.ndarray, desc_mean: np.ndarray, desc_std: np.ndarray) -> np.ndarray:
    """Standardize descriptor columns; leave fingerprint bits as 0/1.

    Mirrors the GNN auxiliary-vector convention (bits unnormalized, descriptors
    z-scored from training data). Without this, Euclidean distance in the raw
    2057-dim space is dominated by molecular weight.
    """
    z = np.asarray(x, dtype=np.float64).copy()
    if z.shape[0] == 0:
        return z
    z[:, FP_BITS:] = (z[:, FP_BITS:] - desc_mean) / desc_std
    return z


# ---------------------------------------------------------------------------
# Batch selectors — ported from code/mc_dropout/mc_predict.py so that method
# semantics match the GNN backends exactly.
# ---------------------------------------------------------------------------

def select_batch_covdrop(sigma: np.ndarray, k: int, jitter: float = 1e-12) -> list[int]:
    """Greedy conditional-variance batch selection (Cholesky).

    Source: mc_predict.select_batch_covdrop.
    """
    n = sigma.shape[0]
    k = min(int(k), n)
    diag = np.clip(np.diag(sigma), jitter, None)
    sigma = sigma.copy()
    for i in range(n):
        if sigma[i, i] < jitter:
            sigma[i, i] = diag[i]
    first = int(np.argmax(np.diag(sigma)))
    selected = [first]
    remaining = [i for i in range(n) if i != first]
    sigma11 = float(max(sigma[first, first], jitter))
    chol = np.array([[math.sqrt(sigma11)]], dtype=np.float64)
    while len(selected) < k and remaining:
        best_j, best_sigma_cond = None, -1.0
        for j in remaining:
            s_jj = float(sigma[j, j])
            cross = sigma[np.ix_(selected, [j])].reshape(-1)
            v = np.linalg.solve(chol, cross)
            sigma_cond = s_jj - float(np.dot(v, v))
            if sigma_cond <= jitter:
                sigma_cond = jitter
            if sigma_cond > best_sigma_cond:
                best_sigma_cond, best_j = sigma_cond, j
        if best_j is None:
            break
        selected.append(best_j)
        remaining.remove(best_j)
        cross = sigma[np.ix_(selected[:-1], [best_j])].reshape(-1)
        v = np.linalg.solve(chol, cross)
        sigma_cond = max(float(sigma[best_j, best_j] - np.dot(v, v)), jitter)
        k_old = chol.shape[0]
        chol_new = np.zeros((k_old + 1, k_old + 1), dtype=np.float64)
        chol_new[:k_old, :k_old] = chol
        chol_new[k_old, :k_old] = v
        chol_new[k_old, k_old] = math.sqrt(sigma_cond)
        chol = chol_new
    return selected


def select_kmeanspp(x: np.ndarray, k: int, rng: np.random.Generator, eps: float = 1e-12) -> list[int]:
    """Greedy k-means++ seeding on an embedding matrix.

    Source: mc_predict.select_kmeanspp.
    """
    x = np.asarray(x, dtype=np.float64)
    n = int(x.shape[0])
    k = min(int(k), n)
    if n == 0 or k <= 0:
        return []
    norms = np.sum(x * x, axis=1)
    first = int(np.argmax(norms))
    selected = [first]
    diff = x - x[first]
    d2 = np.sum(diff * diff, axis=1)
    d2[first] = 0.0
    for _ in range(1, k):
        s = float(np.sum(d2))
        if not np.isfinite(s) or s <= eps:
            j = int(rng.integers(0, n))
        else:
            p = d2 / s
            j = int(rng.choice(n, p=p))
        selected.append(j)
        diff = x - x[j]
        d2 = np.minimum(d2, np.sum(diff * diff, axis=1))
        d2[j] = 0.0
    return selected


def select_coreset_batch(
    labeled_emb: np.ndarray | None,
    pool_emb: np.ndarray,
    k: int,
    epistemic: np.ndarray | None = None,
    weighted: bool = True,
    eps: float = 1e-8,
) -> list[int]:
    """Greedy k-centre (max-min distance) batch selection.

    Source: mc_predict.select_coreset_batch. The initial pool-to-labeled
    distance pass is computed in vectorized chunks rather than the original
    per-row Python loop: in a 2057-dimensional feature space with a few
    thousand pool molecules the loop dominates the whole round.
    """
    n = int(pool_emb.shape[0])
    k = min(int(k), n)
    if n == 0 or k <= 0:
        return []
    if labeled_emb is not None and labeled_emb.shape[0] > 0:
        lab = np.asarray(labeled_emb, dtype=np.float64)
        pool = np.asarray(pool_emb, dtype=np.float64)
        lab_sq = np.sum(lab * lab, axis=1)
        min_dists = np.empty(n, dtype=np.float64)
        chunk = max(1, int(2_000_000 // max(1, lab.shape[0])))
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            block = pool[start:stop]
            d2 = (
                np.sum(block * block, axis=1)[:, None]
                + lab_sq[None, :]
                - 2.0 * (block @ lab.T)
            )
            np.maximum(d2, 0.0, out=d2)
            min_dists[start:stop] = np.sqrt(d2.min(axis=1) + eps)
    else:
        min_dists = np.zeros(n, dtype=np.float64)
    selected: list[int] = []
    selected_mask = np.zeros(n, dtype=bool)
    for _ in range(k):
        scores = (
            (min_dists * (np.asarray(epistemic, dtype=np.float64) + eps))
            if (weighted and epistemic is not None)
            else min_dists
        )
        j = int(np.argmax(np.where(selected_mask, -1.0, scores)))
        selected.append(j)
        selected_mask[j] = True
        diff_new = pool_emb - pool_emb[j]
        min_dists = np.minimum(min_dists, np.sqrt(np.sum(diff_new * diff_new, axis=1) + eps))
    return selected


# ---------------------------------------------------------------------------
# Random Forest predictor with decomposed uncertainty
# ---------------------------------------------------------------------------

class RFUncertaintyModel:
    """Random Forest with per-tree epistemic variance and an aleatoric model."""

    def __init__(
        self,
        n_estimators: int,
        random_state: int,
        n_jobs: int,
        aleatoric_mode: str,
        var_min_samples_leaf: int,
        rf_params: dict[str, Any] | None = None,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.random_state = int(random_state)
        self.n_jobs = int(n_jobs)
        self.aleatoric_mode = str(aleatoric_mode)
        self.var_min_samples_leaf = int(var_min_samples_leaf)
        self.rf_params = dict(rf_params if rf_params is not None else RF_PARAMS)
        self.mean_rf: RandomForestRegressor | None = None
        self.var_rf: RandomForestRegressor | None = None
        self.constant_aleatoric: float = 1e-6
        self.leaf_var_tables: list[dict[int, float]] | None = None
        self.oob_available: bool = False

    def fit(self, x: np.ndarray, y_t: np.ndarray) -> "RFUncertaintyModel":
        needs_oob = self.aleatoric_mode in ("oob_residual_rf", "constant")
        # oob_score requires bootstrap and at least a few samples per tree.
        use_oob = bool(needs_oob and self.rf_params.get("bootstrap", True) and len(y_t) >= 10)
        self.mean_rf = RandomForestRegressor(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            oob_score=use_oob,
            **self.rf_params,
        )
        self.mean_rf.fit(x, y_t)

        oob_pred = getattr(self.mean_rf, "oob_prediction_", None) if use_oob else None
        if oob_pred is not None:
            oob_pred = np.asarray(oob_pred, dtype=np.float64).reshape(-1)
            valid = np.isfinite(oob_pred)
            self.oob_available = bool(valid.any())
        else:
            valid = np.zeros(len(y_t), dtype=bool)
            self.oob_available = False

        if self.aleatoric_mode == "oob_residual_rf":
            if self.oob_available and valid.sum() >= 10:
                sq_res = (np.asarray(y_t, dtype=np.float64)[valid] - oob_pred[valid]) ** 2
                var_params = dict(self.rf_params)
                var_params["min_samples_leaf"] = self.var_min_samples_leaf
                self.var_rf = RandomForestRegressor(
                    n_estimators=self.n_estimators,
                    random_state=self.random_state + 1,
                    n_jobs=self.n_jobs,
                    **var_params,
                )
                self.var_rf.fit(x[valid], sq_res)
                self.constant_aleatoric = float(np.mean(sq_res))
            else:
                # Too few OOB samples to fit a noise model: fall back to a
                # homoscedastic in-bag residual variance.
                resid = np.asarray(y_t, dtype=np.float64) - self.mean_rf.predict(x)
                self.constant_aleatoric = float(max(np.mean(resid ** 2), 1e-6))
        elif self.aleatoric_mode == "constant":
            if self.oob_available and valid.any():
                sq_res = (np.asarray(y_t, dtype=np.float64)[valid] - oob_pred[valid]) ** 2
            else:
                resid = np.asarray(y_t, dtype=np.float64) - self.mean_rf.predict(x)
                sq_res = resid ** 2
            self.constant_aleatoric = float(max(np.mean(sq_res), 1e-6))
        elif self.aleatoric_mode == "leaf_variance":
            self.leaf_var_tables = []
            leaves = self.mean_rf.apply(x)  # (n_samples, n_trees)
            y_arr = np.asarray(y_t, dtype=np.float64)
            global_var = float(max(np.var(y_arr), 1e-6))
            for t in range(leaves.shape[1]):
                table: dict[int, float] = {}
                col = leaves[:, t]
                for leaf_id in np.unique(col):
                    vals = y_arr[col == leaf_id]
                    table[int(leaf_id)] = float(np.var(vals)) if len(vals) > 1 else global_var
                self.leaf_var_tables.append(table)
            self.constant_aleatoric = global_var
        else:
            raise ValueError(f"Unknown aleatoric_mode: {self.aleatoric_mode!r}")
        return self

    def tree_matrix(self, x: np.ndarray) -> np.ndarray:
        """Per-tree predictions, shape (n_trees, n_samples).

        Same orientation as mc_predict.mc_sample_matrix, so the covariance
        selectors can be reused unchanged.

        Computed via ``apply`` plus a leaf-value gather rather than one
        ``predict`` call per tree. ``apply`` traverses every tree for every
        sample in a single parallelized Cython call, where the per-tree loop
        pays 500x the Python and validation overhead for the same arithmetic.
        For a regression tree ``predict`` returns exactly the leaf value, so
        the two are numerically identical.
        """
        assert self.mean_rf is not None
        if x.shape[0] == 0:
            return np.zeros((self.n_estimators, 0), dtype=np.float64)
        leaves = self.mean_rf.apply(x)  # (n_samples, n_trees)
        n_trees = leaves.shape[1]
        out = np.empty((n_trees, x.shape[0]), dtype=np.float64)
        for t, est in enumerate(self.mean_rf.estimators_):
            # Single-output regression: value is (n_nodes, 1, 1).
            out[t] = est.tree_.value.reshape(-1)[leaves[:, t]]
        return out

    def aleatoric(self, x: np.ndarray) -> np.ndarray:
        if x.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        if self.aleatoric_mode == "oob_residual_rf" and self.var_rf is not None:
            return np.maximum(
                np.asarray(self.var_rf.predict(x), dtype=np.float64), 1e-6
            )
        if self.aleatoric_mode == "leaf_variance" and self.leaf_var_tables is not None:
            assert self.mean_rf is not None
            leaves = self.mean_rf.apply(x)
            out = np.zeros(x.shape[0], dtype=np.float64)
            for t, table in enumerate(self.leaf_var_tables):
                col = leaves[:, t]
                out += np.asarray(
                    [table.get(int(leaf_id), self.constant_aleatoric) for leaf_id in col],
                    dtype=np.float64,
                )
            return np.maximum(out / len(self.leaf_var_tables), 1e-6)
        return np.full(x.shape[0], max(self.constant_aleatoric, 1e-6), dtype=np.float64)

    def predict_with_uncertainty(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
        """Return (mean_t, uncertainty dict, per-tree matrix)."""
        trees = self.tree_matrix(x)
        if trees.shape[1] == 0:
            empty = np.zeros(0, dtype=np.float64)
            return empty, {
                "epistemic_var": empty, "aleatoric_var": empty,
                "total_var": empty, "mutual_info": empty,
            }, trees
        mean_t = trees.mean(axis=0)
        epistemic = trees.var(axis=0, ddof=1) if trees.shape[0] > 1 else np.zeros_like(mean_t)
        epistemic = np.maximum(np.nan_to_num(epistemic, nan=0.0), 0.0)
        aleatoric = self.aleatoric(x)
        total = epistemic + aleatoric
        mutual_info = 0.5 * np.log1p(epistemic / np.maximum(aleatoric, 1e-12))
        return mean_t, {
            "epistemic_var": epistemic,
            "aleatoric_var": aleatoric,
            "total_var": total,
            "mutual_info": mutual_info,
        }, trees


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def raw_variance_coverage(
    y_raw: np.ndarray,
    mean_t: np.ndarray,
    total_var: np.ndarray,
    transformer: Any,
    z: float = 1.959963984540054,
) -> dict[str, float]:
    """Coverage and width of UNCALIBRATED +/- z*sigma intervals, original units.

    Reviewer 2 asked that variance across trees be tested for calibration
    rather than assumed calibrated. This measures it before conformal scaling.
    """
    std_t = np.sqrt(np.maximum(np.asarray(total_var, dtype=np.float64), 1e-12))
    lower = transformer.inverse(np.asarray(mean_t, dtype=np.float64) - z * std_t)
    upper = transformer.inverse(np.asarray(mean_t, dtype=np.float64) + z * std_t)
    lo = np.minimum(lower, upper)
    hi = np.maximum(lower, upper)
    y = np.asarray(y_raw, dtype=np.float64)
    if len(y) == 0:
        return {"raw_picp95": float("nan"), "raw_avg_width": float("nan")}
    return {
        "raw_picp95": float(np.mean((y >= lo) & (y <= hi))),
        "raw_avg_width": float(np.mean(hi - lo)),
    }


# ---------------------------------------------------------------------------
# One AL trajectory
# ---------------------------------------------------------------------------

def run_al_for_method(
    *,
    seed: int,
    endpoint_spec: Any,
    method: str,
    artifacts: dict,
    transformer: Any,
    cfg: dict[str, Any],
    out_root: str,
    split_mode: str,
    transform_fit_scope: str,
    feature_cache: dict[str, np.ndarray],
    generator: Any,
) -> list[dict[str, Any]]:
    """Run one seed/endpoint/method RF active-learning loop."""
    endpoint = endpoint_spec.label
    calibration_mode = str(endpoint_spec.calibration)

    initial_df = artifacts["initial_labeled"]
    pool_df = artifacts["pool"]
    val_df = artifacts["validation"]
    test_df = artifacts["test"]
    split_meta = artifacts["metadata"]

    labeled_smiles: list[str] = list(initial_df["smiles"].values)
    labeled_labels_raw: list[float] = list(initial_df["y_true"].astype(float).values)

    # Pool order comes from load_split_artifacts (sorted by pool_order) and is
    # preserved on removal, matching both GNN backends exactly. This is what
    # makes the `random` arm select identical molecules across all backends.
    pool_smiles_all: list[str] = list(pool_df["smiles"].values)
    pool_label_map = {
        str(s): float(y) for s, y in zip(pool_df["smiles"].values, pool_df["y_true"].values)
    }
    pool_idx_map = {
        str(s): int(i)
        for s, i in zip(pool_df["smiles"].values, pool_df["train_pool_idx"].values)
    }

    y_val_raw = val_df["y_true"].to_numpy(dtype=np.float64)
    y_test_raw = test_df["y_true"].to_numpy(dtype=np.float64)
    y_test_t = transformer.transform(y_test_raw)
    test_idx_arr = test_df["test_idx"].to_numpy(dtype=np.int64)
    test_smiles = list(test_df["smiles"].values)
    val_smiles = list(val_df["smiles"].values)

    pred_dir = os.path.join(out_root, "outputs_predictions", split_mode, f"seed{seed}", endpoint, method)
    acq_dir = os.path.join(out_root, "outputs_acquisition", split_mode, f"seed{seed}", endpoint, method)
    metrics_dir = os.path.join(out_root, "outputs", split_mode, f"seed{seed}", endpoint, method)
    meta_dir = os.path.join(out_root, "metadata", split_mode, f"seed{seed}", endpoint, method)
    for d in (pred_dir, acq_dir, metrics_dir, meta_dir):
        os.makedirs(d, exist_ok=True)

    # Random-acquisition RNG — identical formula to both GNN backends.
    base_seed = int(seed) * 100000 + 17
    rng = np.random.default_rng(base_seed + 9000)

    n_estimators = int(cfg["n_estimators"])
    acq_size = int(cfg["acq_size"])
    max_rounds = int(cfg["max_rounds"])
    shortlist_mult = int(cfg["shortlist_multiplier"])
    target_coverage = float(cfg["target_coverage"])

    backend_meta = dict(
        backend=BACKEND_NAME,
        uncertainty_backend=UNCERTAINTY_BACKEND,
        ensemble_size=n_estimators,
        member_seeds="NA",
        mc_passes_acq=0,
        mc_passes_eval=0,
    )

    # Precompute fixed feature blocks.
    x_val = feature_matrix(val_smiles, feature_cache, generator)
    x_test = feature_matrix(test_smiles, feature_cache, generator)

    # Round-0 initial labeled record (schema matches round0_initial_labeled.csv).
    pd.DataFrame({
        "seed": [int(seed)] * len(labeled_smiles),
        "endpoint": [endpoint] * len(labeled_smiles),
        "method": [method] * len(labeled_smiles),
        "backend": [BACKEND_NAME] * len(labeled_smiles),
        "round": [0] * len(labeled_smiles),
        "selection_rank": np.arange(len(labeled_smiles), dtype=np.int64),
        "smiles": labeled_smiles,
        "y_true": np.asarray(labeled_labels_raw, dtype=np.float64),
        "ensemble_size": [n_estimators] * len(labeled_smiles),
        "member_seeds": ["NA"] * len(labeled_smiles),
        "mc_passes_acq": [0] * len(labeled_smiles),
        "mc_passes_eval": [0] * len(labeled_smiles),
    }).to_csv(os.path.join(acq_dir, "round0_initial_labeled.csv"), index=False)

    results: list[dict[str, Any]] = []
    lam = transform_lambda(transformer)

    def fit_round_model(round_idx: int) -> tuple[RFUncertaintyModel, SimpleImputer, np.ndarray, np.ndarray, np.ndarray]:
        """Refit the forest from scratch on the current labeled set."""
        x_lab_raw = feature_matrix(labeled_smiles, feature_cache, generator)
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        # Preprocessing is fitted on labeled training data only.
        x_lab = imputer.fit_transform(x_lab_raw)
        y_lab_t = transformer.transform(np.asarray(labeled_labels_raw, dtype=np.float64))
        # Distinct forest seed per round so refits are not accidentally identical,
        # while remaining a deterministic function of (seed, round).
        model = RFUncertaintyModel(
            n_estimators=n_estimators,
            random_state=base_seed + 100 * int(round_idx) + 3,
            n_jobs=int(cfg["n_jobs"]),
            aleatoric_mode=str(cfg["aleatoric_mode"]),
            var_min_samples_leaf=int(cfg["var_min_samples_leaf"]),
            rf_params=cfg["rf_params"],
        ).fit(x_lab, y_lab_t)
        desc_block = x_lab[:, FP_BITS:]
        desc_mean = desc_block.mean(axis=0)
        desc_std = np.maximum(desc_block.std(axis=0), 1e-8)
        return model, imputer, x_lab, desc_mean, desc_std

    round_t0 = time.time()

    def eval_and_save(
        model: RFUncertaintyModel,
        imputer: SimpleImputer,
        round_idx: int,
    ) -> dict[str, Any]:
        labeled_count = len(labeled_smiles)

        mean_val, unc_val, _ = model.predict_with_uncertainty(imputer.transform(x_val))
        calibrator = calibrate_on_validation(
            y_val_raw=y_val_raw,
            mean_val=mean_val,
            total_var_val=unc_val["total_var"],
            transformer=transformer,
            target_coverage=target_coverage,
            max_bins=int(cfg["calib_bins"]),
            min_bin=int(cfg["calib_min_bin"]),
            calibration_mode=calibration_mode,
        )
        raw_val = raw_variance_coverage(y_val_raw, mean_val, unc_val["total_var"], transformer)

        mean_test, unc_test, _ = model.predict_with_uncertainty(imputer.transform(x_test))
        lower_t, upper_t, interval_var_t = apply_calibrator_bounds(
            mean_test, unc_test["total_var"], calibrator
        )
        y_pred = transformer.inverse(mean_test)
        lower = transformer.inverse(lower_t)
        upper = transformer.inverse(upper_t)
        lower_o = np.minimum(lower, upper)
        upper_o = np.maximum(lower, upper)
        covered = ((y_test_raw >= lower_o) & (y_test_raw <= upper_o)).astype(np.int64)

        met = compute_metrics(
            y_true=y_test_raw,
            y_pred=y_pred,
            lower=lower_o,
            upper=upper_o,
            pred_mean_t=mean_test,
            total_var=unc_test["total_var"],
            y_true_t=y_test_t,
            target_coverage=target_coverage,
        )
        raw_test = raw_variance_coverage(y_test_raw, mean_test, unc_test["total_var"], transformer)

        n = len(test_smiles)
        pd.DataFrame({
            "seed": [int(seed)] * n,
            "endpoint": [endpoint] * n,
            "backend": [BACKEND_NAME] * n,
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
            "lower": lower_o,
            "upper": upper_o,
            "aleatoric_var": unc_test["aleatoric_var"],
            "epistemic_var": unc_test["epistemic_var"],
            "total_var": unc_test["total_var"],
            "interval_var_t": interval_var_t,
            "mutual_info": unc_test["mutual_info"],
            "covered": covered,
            "abs_error": np.abs(y_test_raw - y_pred),
            "sq_error": (y_test_raw - y_pred) ** 2,
            "calibration_mode": [str(calibrator.get("mode", ""))] * n,
            "uncertainty_backend": [UNCERTAINTY_BACKEND] * n,
            "ensemble_size": [n_estimators] * n,
            "member_seeds": ["NA"] * n,
            "mc_passes_acq": [0] * n,
            "mc_passes_eval": [0] * n,
        }).to_csv(os.path.join(pred_dir, f"round{round_idx}_test_predictions.csv"), index=False)

        run_meta: dict[str, Any] = {
            **backend_meta,
            "seed": int(seed),
            "endpoint": endpoint,
            "method": method,
            "round": int(round_idx),
            "labeled": int(labeled_count),
            "round_wall_time_sec": time.time() - round_t0,
            "split_mode": split_mode,
            "split_artifact_paths": {k: str(v) for k, v in artifacts["paths"].items()},
            "initial_labeled_artifact_path": str(artifacts["paths"]["initial_labeled"]),
            "initial_size": int(len(initial_df)),
            "acq_size": acq_size,
            "max_rounds": max_rounds,
            "shortlist_multiplier": shortlist_mult,
            "shortlist_applies_to": sorted(SHORTLIST_METHODS),
            "target_transform": str(endpoint_spec.target_transform),
            "transform_fit_scope": transform_fit_scope,
            "transform_lambda": lam,
            "calibration_mode": str(calibrator.get("mode", "")),
            "calibration_target_coverage": target_coverage,
            "warm_start_or_cold_start": "cold_start",
            "warm_start_scope": "none_refit_from_scratch_each_round",
            "predictor": "RandomForestRegressor",
            "feature_set": "ECFP4_2048_radius2_chiral_plus_9_RDKit_descriptors",
            "rf_params": {**cfg["rf_params"], "n_estimators": n_estimators},
            "aleatoric_mode": str(cfg["aleatoric_mode"]),
            "var_min_samples_leaf": int(cfg["var_min_samples_leaf"]),
            "oob_available": bool(model.oob_available),
            "diversity_space": "standardized_input_features_not_gradient_embedding",
            "coreset_weighted": bool(method == "coreset_weighted"),
            "preprocessing": "median imputation fit on labeled training data only",
            "hyperparameter_selection": "none_prespecified",
            "uncalibrated_validation": raw_val,
            "uncalibrated_test": raw_test,
            "test_used_for_selection_or_fitting": False,
            "dataset": split_meta.get("dataset", "OpenADMET ExpansionRx"),
            "device": "cpu",
            "cuda_available": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(os.path.join(meta_dir, f"round{round_idx}_run_meta.json"), "w") as fh:
            json.dump(run_meta, fh, indent=2, sort_keys=True, default=str)
            fh.write("\n")

        row = {
            **{k: float(v) for k, v in met.items()},
            "round": int(round_idx),
            "labeled": int(labeled_count),
            "raw_picp95_test": raw_test["raw_picp95"],
            "raw_avg_width_test": raw_test["raw_avg_width"],
            "raw_picp95_val": raw_val["raw_picp95"],
            "calibration_mode": str(calibrator.get("mode", "")),
        }
        print(
            f"[rf|{endpoint}|{method}|s{seed}|r{round_idx}] "
            f"n={labeled_count} RMSE={met['RMSE']:.4f} MAE={met['MAE']:.4f} "
            f"PICP={met['PICP95']:.4f} rawPICP={raw_test['raw_picp95']:.4f} "
            f"NLL={met['NLL']:.4f} ACE={met['ACE95']:.4f}",
            flush=True,
        )
        return row

    # ── Round 0 ────────────────────────────────────────────────────────────
    model, imputer, x_lab, desc_mean, desc_std = fit_round_model(0)
    results.append(eval_and_save(model, imputer, 0))

    # ── AL rounds ──────────────────────────────────────────────────────────
    round_num = 0
    while pool_smiles_all and round_num < max_rounds:
        round_num += 1
        round_t0 = time.time()
        k = min(acq_size, len(pool_smiles_all))

        x_pool_raw = feature_matrix(pool_smiles_all, feature_cache, generator)
        x_pool = imputer.transform(x_pool_raw)

        if method == "random":
            # Identical RNG stream and pool ordering as both GNN backends.
            # The draw does not depend on any score, so the pool is left
            # unscored and only the selected rows are evaluated for logging.
            # Exactly equivalent output, at 1/70th of the scoring cost.
            idx_rel = rng.permutation(len(pool_smiles_all))[:k].tolist()
            idx_sel = np.asarray(idx_rel, dtype=int)
            _, unc_sel, _ = model.predict_with_uncertainty(x_pool[idx_sel])
            sel_unc = {key: np.asarray(val) for key, val in unc_sel.items()}
            unc_pool = None
            trees_pool = None
            pool_epistemic = None
            pool_aleatoric = None
        else:
            _, unc_pool, trees_pool = model.predict_with_uncertainty(x_pool)
            pool_epistemic = unc_pool["epistemic_var"]
            pool_aleatoric = unc_pool["aleatoric_var"]
            sel_unc = None

        def shortlist_indices() -> np.ndarray:
            m_short = min(len(pool_smiles_all), k * shortlist_mult)
            return np.argsort(-pool_epistemic)[:m_short]

        if method == "random":
            pass  # already selected above

        elif method == "epistemic":
            idx_rel = np.argsort(-pool_epistemic)[:k].tolist()

        elif method in ("noiseaware", "noise_aware", "noise"):
            ale = pool_aleatoric
            if not np.any(ale > 0):
                ale = np.ones_like(pool_epistemic)
            scores = pool_epistemic / np.maximum(ale, 1e-12)
            idx_rel = np.argsort(-scores)[:k].tolist()

        elif method == "covdrop":
            idx_short = shortlist_indices()
            sample_mat = trees_pool[:, idx_short]
            if sample_mat.shape[0] < 2:
                idx_rel = [int(idx_short[i]) for i in np.argsort(-sample_mat.var(axis=0))[:k]]
            else:
                sigma = np.cov(sample_mat, rowvar=False) + np.eye(sample_mat.shape[1]) * 1e-9
                idx_rel = [int(idx_short[i]) for i in select_batch_covdrop(sigma, k)]

        elif method == "batchbald":
            idx_short = shortlist_indices()
            sample_mat = trees_pool[:, idx_short]
            if sample_mat.shape[0] < 2:
                idx_rel = [int(idx_short[i]) for i in np.argsort(-sample_mat.var(axis=0))[:k]]
            else:
                sigma_ep = np.cov(sample_mat, rowvar=False) + np.eye(sample_mat.shape[1]) * 1e-9
                ale = pool_aleatoric[idx_short]
                if not np.any(ale > 0):
                    ale = np.ones(sigma_ep.shape[0], dtype=np.float64)
                dinv = 1.0 / np.sqrt(np.maximum(ale, 1e-6))
                sigma_n = (sigma_ep * dinv[None, :]) * dinv[:, None]
                m_mat = np.eye(sigma_n.shape[0]) + sigma_n + np.eye(sigma_n.shape[0]) * 1e-9
                idx_rel = [int(idx_short[i]) for i in select_batch_covdrop(m_mat, k)]

        elif method == "badge":
            idx_short = shortlist_indices()
            z_short = diversity_space(x_pool[idx_short], desc_mean, desc_std)
            w = np.sqrt(np.maximum(pool_epistemic[idx_short], 0.0)).reshape(-1, 1)
            idx_rel = [int(idx_short[i]) for i in select_kmeanspp(z_short * w, k, rng)]

        elif method in ("coreset", "coreset_weighted"):
            z_pool = diversity_space(x_pool, desc_mean, desc_std)
            z_lab = diversity_space(x_lab, desc_mean, desc_std)
            idx_rel = select_coreset_batch(
                z_lab, z_pool, k,
                epistemic=pool_epistemic,
                weighted=bool(method == "coreset_weighted"),
            )

        else:
            raise ValueError(f"Unknown acquisition method: {method!r}")

        idx_arr = np.asarray(idx_rel, dtype=int)
        new_smiles = [pool_smiles_all[i] for i in idx_arr]
        new_labels_raw = [pool_label_map[s] for s in new_smiles]
        new_pool_idx = [pool_idx_map.get(s, -1) for s in new_smiles]

        # Scores for the selected rows: these are the values that actually
        # drove the selection, not a cheaper screening estimate.
        if sel_unc is not None:
            log_unc = sel_unc
        else:
            log_unc = {key: np.asarray(val)[idx_arr] for key, val in unc_pool.items()}

        # Logged scores are the exact scores that drove this selection.
        pd.DataFrame({
            "seed": [int(seed)] * k,
            "endpoint": [endpoint] * k,
            "method": [method] * k,
            "backend": [BACKEND_NAME] * k,
            "round": [int(round_num)] * k,
            "selection_rank": np.arange(k, dtype=np.int64),
            "pool_idx": new_pool_idx,
            "smiles": new_smiles,
            "true_label": np.asarray(new_labels_raw, dtype=np.float64),
            "epistemic_var": log_unc["epistemic_var"],
            "aleatoric_var": log_unc["aleatoric_var"],
            "total_var": log_unc["total_var"],
            "mutual_info": log_unc["mutual_info"],
            "ensemble_size": [n_estimators] * k,
            "member_seeds": ["NA"] * k,
            "mc_passes_acq": [0] * k,
            "mc_passes_eval": [0] * k,
        }).to_csv(os.path.join(acq_dir, f"round{round_num}_selected.csv"), index=False)

        selected_set = set(new_smiles)
        pool_smiles_all = [s for s in pool_smiles_all if s not in selected_set]
        labeled_smiles.extend(new_smiles)
        labeled_labels_raw.extend(new_labels_raw)

        # Cold start: a fresh forest on the enlarged labeled set.
        model, imputer, x_lab, desc_mean, desc_std = fit_round_model(round_num)
        results.append(eval_and_save(model, imputer, round_num))

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_csv(value: str, cast=str) -> list:
    return [cast(x.strip()) for x in str(value).split(",") if str(x).strip()]


def resolve_endpoint_spec(label: str) -> Any:
    for spec in ENDPOINT_SPECS:
        if spec.label == label or label in getattr(spec, "aliases", ()):
            return spec
    raise KeyError(f"Unknown endpoint {label!r}")


def parse_args() -> Any:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split_root", default="outputs_splits_final",
                   help="Locked split artifact root (read-only).")
    p.add_argument("--out_root", default="out_rf_al")
    p.add_argument("--split_mode", default="cluster", choices=["cluster", "random", "scaffold"])
    p.add_argument("--endpoints", default=",".join(PAPER_ENDPOINTS))
    p.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    p.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    p.add_argument("--mode", default="paper", choices=["paper", "fast"],
                   help="fast = smoke test (fewer trees and rounds).")
    p.add_argument("--n_estimators", type=int, default=500)
    p.add_argument("--min_samples_leaf", type=int, default=1)
    p.add_argument("--max_features", default="sqrt")
    p.add_argument("--aleatoric_mode", default="oob_residual_rf",
                   choices=["oob_residual_rf", "leaf_variance", "constant"])
    p.add_argument("--var_min_samples_leaf", type=int, default=5)
    p.add_argument("--acq_size", type=int, default=DEFAULT_ACQ_SIZE)
    p.add_argument("--max_rounds", type=int, default=DEFAULT_MAX_ROUNDS)
    p.add_argument("--shortlist_multiplier", type=int, default=SHORTLIST_MULTIPLIER)
    p.add_argument("--transform_fit_scope", default="train_pool",
                   choices=["train_pool", "initial_labeled"],
                   help="train_pool matches the locked GNN protocol (and its "
                        "disclosed pool-label leakage); initial_labeled is "
                        "leakage-free.")
    p.add_argument("--target_coverage", type=float, default=DEFAULT_TARGET_COVERAGE)
    p.add_argument("--calib_bins", type=int, default=MAX_CONFORMAL_BINS)
    p.add_argument("--calib_min_bin", type=int, default=MIN_CONFORMAL_BIN_SIZE)
    p.add_argument("--n_jobs", type=int, default=8)
    p.add_argument("--skip_existing", action="store_true",
                   help="Skip any (endpoint, seed, method) trajectory whose "
                        "metrics.csv already exists. Makes long runs resumable.")
    p.add_argument("--no_summary", action="store_true",
                   help="Skip the across-seed summary. Use when sharding by "
                        "seed, then rebuild with aggregate_rf_summary.py.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    endpoints = parse_csv(args.endpoints)
    seeds = parse_csv(args.seeds, int)
    methods = parse_csv(args.methods)

    n_estimators = int(args.n_estimators)
    max_rounds = int(args.max_rounds)
    if args.mode == "fast":
        n_estimators = min(n_estimators, 50)
        max_rounds = min(max_rounds, 2)

    rf_params = dict(RF_PARAMS)
    rf_params["min_samples_leaf"] = int(args.min_samples_leaf)
    rf_params["max_features"] = args.max_features

    cfg: dict[str, Any] = {
        "n_estimators": n_estimators,
        "rf_params": rf_params,
        "aleatoric_mode": args.aleatoric_mode,
        "var_min_samples_leaf": int(args.var_min_samples_leaf),
        "acq_size": int(args.acq_size),
        "max_rounds": max_rounds,
        "shortlist_multiplier": int(args.shortlist_multiplier),
        "target_coverage": float(args.target_coverage),
        "calib_bins": int(args.calib_bins),
        "calib_min_bin": int(args.calib_min_bin),
        "n_jobs": int(args.n_jobs),
    }

    os.makedirs(args.out_root, exist_ok=True)
    # Written atomically: many (endpoint, seed) tasks may share one out_root.
    cfg_path = os.path.join(args.out_root, "run_config.json")
    cfg_tmp = f"{cfg_path}.{os.getpid()}.tmp"
    with open(cfg_tmp, "w") as fh:
        json.dump({
            "backend": BACKEND_NAME,
            "uncertainty_backend": UNCERTAINTY_BACKEND,
            "endpoints": endpoints,
            "seeds": seeds,
            "methods": methods,
            "split_root": str(args.split_root),
            "split_mode": args.split_mode,
            "mode": args.mode,
            "transform_fit_scope": args.transform_fit_scope,
            "shortlist_applies_to": sorted(SHORTLIST_METHODS),
            "warm_start": False,
            "note": (
                "RF acquisition backend: the forest both predicts and drives "
                "acquisition, refit from scratch each round. Diversity methods "
                "operate in standardized input feature space, not a learned "
                "embedding, and are not BADGE gradient embeddings."
            ),
            **cfg,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(cfg_tmp, cfg_path)

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS, fpSize=FP_BITS, includeChirality=True,
    )
    feature_cache: dict[str, np.ndarray] = {}
    all_results: dict[str, dict[str, list[pd.DataFrame]]] = {}

    for endpoint in endpoints:
        spec = resolve_endpoint_spec(endpoint)
        all_results.setdefault(endpoint, {})
        for seed in seeds:
            artifacts = load_split_artifacts(args.split_root, args.split_mode, seed, endpoint)

            # Target transform: fitted once per seed/endpoint, then frozen, as
            # in the locked protocol. train_pool reproduces the GNN runs (and
            # their disclosed pool-label leakage); initial_labeled is clean.
            if args.transform_fit_scope == "initial_labeled":
                fit_labels = artifacts["initial_labeled"]["y_true"].to_numpy(dtype=np.float64)
            else:
                fit_labels = artifacts["train_pool"]["y_true"].to_numpy(dtype=np.float64)
            transformer = make_transformer(spec.target_transform).fit(fit_labels)

            for method in methods:
                mpath = os.path.join(
                    args.out_root, "outputs", args.split_mode, f"seed{seed}",
                    endpoint, method, "metrics.csv",
                )
                if args.skip_existing and os.path.isfile(mpath):
                    # metrics.csv is written only after a trajectory completes,
                    # so its presence is a safe resume marker.
                    all_results[endpoint].setdefault(method, []).append(pd.read_csv(mpath))
                    print(f"[rf|{endpoint}|{method}|s{seed}] skip (already complete)", flush=True)
                    continue
                res = run_al_for_method(
                    seed=seed,
                    endpoint_spec=spec,
                    method=method,
                    artifacts=artifacts,
                    transformer=transformer,
                    cfg=cfg,
                    out_root=args.out_root,
                    split_mode=args.split_mode,
                    transform_fit_scope=args.transform_fit_scope,
                    feature_cache=feature_cache,
                    generator=generator,
                )
                df_res = pd.DataFrame(res)
                all_results[endpoint].setdefault(method, []).append(df_res)
                os.makedirs(os.path.dirname(mpath), exist_ok=True)
                df_res.to_csv(mpath, index=False)

    # Per-method summary (mean +/- std across seeds), same layout as the GNN roots.
    # Skipped when sharding by seed, since each shard sees only its own seeds.
    for endpoint, methods_dict in ({} if args.no_summary else all_results).items():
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
                for mk in ("RMSE", "MAE", "PICP95", "AvgIntWidth", "NLL", "ACE95",
                           "labeled", "raw_picp95_test"):
                    if mk not in metric_rows[0]:
                        continue
                    vals = np.array([float(row[mk]) for row in metric_rows], dtype=np.float64)
                    entry[f"{mk}_mean"] = float(np.mean(vals))
                    entry[f"{mk}_std"] = float(np.std(vals, ddof=0))
                rows_summary.append(entry)
            if not rows_summary:
                continue
            sdir = os.path.join(args.out_root, "outputs_summary", args.split_mode, endpoint, method)
            os.makedirs(sdir, exist_ok=True)
            pd.DataFrame(rows_summary).sort_values("round").to_csv(
                os.path.join(sdir, "metrics_mean_std.csv"), index=False
            )

    print(f"[done] out={args.out_root}", flush=True)


if __name__ == "__main__":
    main()

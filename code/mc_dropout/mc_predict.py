#!/usr/bin/env python3
"""MC-Dropout model, training, stochastic prediction, calibration, acquisition.

Extracted from code/mc-dropout/mc-*.py — all endpoint scripts share identical
implementations of these functions.  No scientific logic has changed.

Protocol invariants preserved:
  - BayesianGNN architecture (GINEConv + GlobalAttention + heteroscedastic head).
  - MC-Dropout inference: model.train() with @torch.no_grad() for T passes.
  - Gaussian NLL loss on transformed targets.
  - Warm-start: one model persists across rounds (caller responsibility).
  - Calibration: picp_original_mondrian for most endpoints; ctau_mondrian for
    Caco-2 Permeability Efflux (dispatched by EndpointSpec.calibration).
  - Acquisition: random, epistemic, noiseaware, covdrop, batchbald, badge, coreset.
  - Random acquisition RNG formula: base_seed = seed * 100000 + 17; rng += 9000.
"""
from __future__ import annotations

import math
import os
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, GlobalAttention, global_mean_pool
from torch_geometric.nn.norm import GraphNorm
from torch_geometric.utils.smiles import from_smiles

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors
from rdkit.Chem import rdFingerprintGenerator as rfg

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
# Dimension constants — must match ATOM_SIZES / BOND_SIZES in mc-*.py
# ---------------------------------------------------------------------------

PRETRAINED_DIM = 768
FP_DIM = 2048
RD_DIM = 9
AUX_DIM = FP_DIM + RD_DIM  # 2057

ATOM_SIZES = [119, 9, 11, 12, 9, 5, 9, 2, 2]
BOND_SIZES = [27, 6, 2]

_RD_DESC_FUNCS = [
    Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA,
    Descriptors.NumHAcceptors, Descriptors.NumHDonors,
    Descriptors.HeavyAtomCount, Descriptors.NumRotatableBonds,
    Descriptors.FractionCSP3, Descriptors.RingCount,
]

# ---------------------------------------------------------------------------
# Utility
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


def set_all_seeds(seed: int) -> int:
    """Seed Python, NumPy, PyTorch CPU, and CUDA for one reproducible run."""

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def _seed_worker(worker_id: int) -> None:
    ws = torch.initial_seed() % (2 ** 32)
    np.random.seed(ws)
    random.seed(ws)


def resolve_device(dev: str) -> str:
    """Resolve a requested device string to an available torch device name."""

    d = str(dev).strip().lower()
    if d == "cpu":
        return "cpu"
    if d == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Target transformers — verbatim from ensemble/run_active_learning.py
# (ported there from mc-dropout endpoint scripts)
# ---------------------------------------------------------------------------

class IdentityTransformer:
    """No-op target transformer for endpoints trained in original target space."""

    def fit(self, y: Any) -> "IdentityTransformer":
        return self

    def transform(self, y: Any) -> np.ndarray:
        return _safe_arr(y, fill=0.0)

    def inverse(self, z: Any) -> np.ndarray:
        return _safe_arr(z, fill=0.0)


class YeoJohnsonTransformer:
    """Source: mc-hlm.py YeoJohnsonTransformer (standardize=True, z_clip=80)."""

    def __init__(
        self,
        standardize: bool = True,
        z_clip: float = 80.0,
        y_clip_abs: float = 1e6,
    ) -> None:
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
        z = self._pt.transform(
            np.asarray(y, dtype=np.float64).reshape(-1, 1)
        ).reshape(-1)
        return _safe_arr(z, fill=0.0)

    def inverse(self, z: Any) -> np.ndarray:
        if self._pt is None:
            return _safe_arr(z, fill=0.0)
        zc = _safe_arr(
            z, fill=0.0, clip_min=-self.z_clip, clip_max=self.z_clip
        ).reshape(-1, 1)
        y = self._pt.inverse_transform(zc).reshape(-1)
        return _safe_arr(y, fill=0.0, clip_min=-self.y_clip_abs, clip_max=self.y_clip_abs)


class YeoJohnsonBoundedTransformer:
    """Source: mc-mbpb.py YeoJohnsonTransformer (bounded 0–100 variant)."""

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
        z = self._pt.transform(
            np.asarray(y, dtype=np.float64).reshape(-1, 1)
        ).reshape(-1)
        return _safe_arr(z, fill=0.0)

    def inverse(self, z: Any) -> np.ndarray:
        if self._pt is None:
            return _safe_arr(z, fill=self.y_min, clip_min=self.y_min, clip_max=self.y_max)
        zc = _safe_arr(
            z, fill=0.0, clip_min=-self.z_clip, clip_max=self.z_clip
        ).reshape(-1, 1)
        y = self._pt.inverse_transform(zc).reshape(-1)
        return _safe_arr(y, fill=self.y_min, clip_min=self.y_min, clip_max=self.y_max)


class BoxCoxShiftTransformer:
    """Source: mc-efflux.py BoxCoxShiftTransformer (shift→positive, Box-Cox)."""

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
# Graph featurization
# ---------------------------------------------------------------------------

def smiles_to_ecfp_bits(smi: str, nBits: int = FP_DIM, radius: int = 2) -> np.ndarray:
    """Return an ECFP fingerprint vector for one molecule."""

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return np.zeros(nBits, dtype=np.float32)
    gen = rfg.GetMorganGenerator(radius=radius, fpSize=nBits, includeChirality=True)
    bv = gen.GetFingerprint(mol)
    arr = np.zeros((nBits,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(bv, arr)
    return arr.astype(np.float32)


def basic_rdkit_desc(smi: str) -> np.ndarray:
    """Compute the fixed RDKit descriptor block used in auxiliary features."""

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return np.zeros(len(_RD_DESC_FUNCS), dtype=np.float32)
    return np.array([f(mol) for f in _RD_DESC_FUNCS], dtype=np.float32)


def build_graphs(smiles_list: list[str]) -> dict:
    """Build {smi: PyG Data} with aux tensor for each unique SMILES."""
    graphs: dict = {}
    for smi in _tqdm(smiles_list, desc="Build graphs", leave=False):
        if smi in graphs:
            continue
        data = from_smiles(smi, with_hydrogen=False, kekulize=False)
        data.smi = smi
        fp = smiles_to_ecfp_bits(smi)
        desc = basic_rdkit_desc(smi)
        aux = np.concatenate([fp, desc], axis=0)
        data.aux = torch.tensor(aux, dtype=torch.float).unsqueeze(0)
        graphs[smi] = data
    return graphs


def compute_aux_stats(
    graphs: dict, smiles_list: list[str]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aux normalization stats from train_pool SMILES.

    FP dimensions: not normalized (left as 0/1 bits).
    RDKit descriptor dimensions: normalized by train_pool mean/std.
    Matches compute_global_aux_stats() in mc-logd.py and siblings.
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
# Model — BayesianGNN with dropout-active stochastic inference
# ---------------------------------------------------------------------------

class AtomEncoder(nn.Module):
    """Embedding block for categorical atom features from torch-geometric."""

    def __init__(self, sizes: list[int], dim: int = 16) -> None:
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(s, dim) for s in sizes])
        self.out_dim = dim * len(sizes)

    def forward(self, x_idx: torch.Tensor) -> torch.Tensor:
        return torch.cat([emb(x_idx[:, i]) for i, emb in enumerate(self.embs)], dim=1)


class BondEncoder(nn.Module):
    """Embedding block for categorical bond features from torch-geometric."""

    def __init__(self, sizes: list[int], dims: tuple[int, ...] = (16, 8, 2)) -> None:
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(s, d) for s, d in zip(sizes, dims)])
        self.out_dim = int(sum(dims))

    def forward(self, e_idx: torch.Tensor) -> torch.Tensor:
        return torch.cat([emb(e_idx[:, i]) for i, emb in enumerate(self.embs)], dim=1)


class BayesianGNN(nn.Module):
    """GINE-based heteroscedastic regressor used with dropout-active inference."""

    def __init__(
        self,
        hidden_dim: int = 256,
        gnn_layers: int = 4,
        dropout_rate: float = 0.20,
        use_pretrained: bool = False,
        pretrained_dim: int = PRETRAINED_DIM,
        atom_emb_dim: int = 16,
        bond_emb_dims: tuple[int, ...] = (16, 8, 2),
        aux_dim: int = AUX_DIM,
        heteroscedastic: bool = True,
        feature_view: str = "fusion",
    ) -> None:
        super().__init__()
        self.use_pretrained = use_pretrained
        self.aux_dim = aux_dim
        self.heteroscedastic = heteroscedastic
        if feature_view not in ("fusion", "graph", "fingerprint", "descriptors"):
            raise ValueError(f"Unknown feature view: {feature_view}")
        if feature_view != "fusion" and use_pretrained:
            raise ValueError("Pretrained embeddings require the fusion feature view")
        self.feature_view = feature_view
        self.uses_graph = feature_view in ("fusion", "graph")
        if self.uses_graph:
            self.atom_enc = AtomEncoder(ATOM_SIZES, dim=atom_emb_dim)
            self.bond_enc = BondEncoder(BOND_SIZES, dims=bond_emb_dims)
            self.convs: nn.ModuleList = nn.ModuleList()
            self.gnorms: nn.ModuleList = nn.ModuleList()
            self.vn_mlps: nn.ModuleList = nn.ModuleList()
            in_dim_first = self.atom_enc.out_dim
            for i in range(gnn_layers):
                in_dim = in_dim_first if i == 0 else hidden_dim
                self.convs.append(
                    GINEConv(
                        nn.Sequential(
                            nn.Linear(in_dim, hidden_dim),
                            nn.ReLU(),
                            nn.Linear(hidden_dim, hidden_dim),
                        ),
                        train_eps=True,
                        edge_dim=self.bond_enc.out_dim,
                    )
                )
                self.gnorms.append(GraphNorm(hidden_dim))
                self.vn_mlps.append(
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Linear(hidden_dim, hidden_dim),
                    )
                )
        self.dropout = nn.Dropout(dropout_rate)
        self.relu = nn.ReLU()
        if self.uses_graph:
            self.att_pool = GlobalAttention(nn.Sequential(nn.Linear(hidden_dim, 1)))
        feature_widths = {
            "fusion": hidden_dim + aux_dim,
            "graph": hidden_dim,
            "fingerprint": FP_DIM,
            "descriptors": RD_DIM,
        }
        final_in = feature_widths[feature_view] + (pretrained_dim if use_pretrained else 0)
        self.mu_head = nn.Sequential(
            nn.Linear(final_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1, bias=False),
        )
        self.logvar_head = (
            nn.Sequential(
                nn.Linear(final_in, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_dim, 1, bias=False),
            )
            if self.heteroscedastic
            else None
        )

    def _trunk(self, data: Any) -> torch.Tensor:
        x = self.atom_enc(data.x)
        edge_attr = self.bond_enc(data.edge_attr)
        edge_index, batch = data.edge_index, data.batch
        for conv, gnorm, vn_mlp in zip(self.convs, self.gnorms, self.vn_mlps):
            x_res = x
            x = conv(x, edge_index, edge_attr)
            g = global_mean_pool(x, batch)
            v = vn_mlp(g)
            x = x + v[batch]
            x = gnorm(x, batch)
            x = self.relu(x)
            x = self.dropout(x)
            if x_res.shape == x.shape:
                x = x + x_res
        return self.att_pool(x, batch)

    def _feat_concat(
        self, data: Any, g_x: torch.Tensor, pretrained_emb: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.feature_view == "graph":
            return g_x
        aux = (
            (data.aux - data.aux_mean) / data.aux_std
            if hasattr(data, "aux")
            else torch.zeros((g_x.size(0), self.aux_dim), device=g_x.device)
        )
        feats = [g_x, aux.to(g_x.device)]
        if self.use_pretrained and pretrained_emb is not None:
            if pretrained_emb.dim() == 1:
                pretrained_emb = pretrained_emb.unsqueeze(0)
            pretrained_emb = pretrained_emb.to(g_x.device)
            if pretrained_emb.size(0) == 1:
                pretrained_emb = pretrained_emb.expand(g_x.size(0), -1)
            feats.append(pretrained_emb)
        return torch.cat(feats, dim=1)

    def forward(
        self, data: Any, pretrained_emb: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.uses_graph:
            g_x = self._trunk(data)
            h = self._feat_concat(data, g_x, pretrained_emb)
        else:
            aux = (data.aux - data.aux_mean) / data.aux_std
            h = aux[:, :FP_DIM] if self.feature_view == "fingerprint" else aux[:, FP_DIM:]
        mu = self.mu_head(h).view(-1)
        mu = torch.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
        if self.heteroscedastic and (self.logvar_head is not None):
            log_var = torch.clamp(self.logvar_head(h).view(-1), -10.0, 5.0)
            log_var = torch.nan_to_num(log_var, nan=0.0, posinf=5.0, neginf=-10.0)
        else:
            log_var = None
        return mu, log_var

    @torch.no_grad()
    def encode(
        self,
        data: Any,
        pretrained_emb: torch.Tensor | None = None,
        return_h: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.uses_graph:
            raise ValueError("Graph embeddings require a graph feature view")
        g_x = self._trunk(data)
        if return_h:
            return g_x, self._feat_concat(data, g_x, pretrained_emb)
        return g_x, None


# ---------------------------------------------------------------------------
# Loss, scheduler, data loader
# ---------------------------------------------------------------------------

def gaussian_nll(
    mu: torch.Tensor, log_var: torch.Tensor | None, y: torch.Tensor
) -> torch.Tensor:
    """Return per-example Gaussian NLL, falling back to squared error if needed."""

    if log_var is None:
        return F.mse_loss(mu, y, reduction="none")
    inv_var = torch.exp(-log_var)
    return 0.5 * (inv_var * (y - mu) ** 2 + log_var)


def make_scheduler(
    optimizer: Any, num_epochs: int, warmup_frac: float = 0.12, min_lr: float = 8e-6
) -> Any:
    """Build the warmup-plus-cosine learning-rate schedule used by training."""

    warm = max(1, int(num_epochs * warmup_frac))
    cosine = max(1, num_epochs - warm)
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
    return SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.2, end_factor=1.0, total_iters=warm),
            CosineAnnealingLR(optimizer, T_max=cosine, eta_min=min_lr),
        ],
        milestones=[warm],
    )


def make_loader(
    dataset_list: list,
    batch_size: int,
    shuffle: bool,
    device: str,
    workers: int = 0,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Create the torch-geometric DataLoader with deterministic worker seeding."""

    workers = int(workers)
    kw: dict = dict(
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(workers > 0),
        generator=generator,
    )
    if workers > 0:
        kw["prefetch_factor"] = 2
        kw["worker_init_fn"] = _seed_worker
    return DataLoader(dataset_list, **kw)


def train_model(
    model: BayesianGNN,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: Any,
    device: str,
    num_epochs: int = 120,
    patience: int = 15,
    desc: str = "train",
    grad_clip: float = 1.0,
    scaler: Any = None,
) -> BayesianGNN:
    """Train or fine-tune the MC-Dropout model and restore the best validation state."""

    best_val, best_state, wait = float("inf"), None, 0
    sched = make_scheduler(optimizer, num_epochs=num_epochs, warmup_frac=0.12)
    for _ in _tqdm(range(1, num_epochs + 1), desc=f"{desc} (epochs)", leave=False):
        model.train()
        for batch in train_loader:
            batch = batch.to(device, non_blocking=True)
            emb = (
                batch.pretrained_emb.to(device, non_blocking=True)
                if (model.use_pretrained and hasattr(batch, "pretrained_emb"))
                else None
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                mu, log_var = model(batch, pretrained_emb=emb)
                y_true = batch.y.to(device).view(-1)
                loss = (
                    gaussian_nll(mu, log_var, y_true).mean()
                    if (model.heteroscedastic and log_var is not None)
                    else F.mse_loss(mu, y_true)
                )
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                optimizer.step()

        model.eval()
        val_total, n_graphs = 0.0, 0
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device == "cuda")):
            for batch in val_loader:
                batch = batch.to(device, non_blocking=True)
                emb = (
                    batch.pretrained_emb.to(device, non_blocking=True)
                    if (model.use_pretrained and hasattr(batch, "pretrained_emb"))
                    else None
                )
                mu, log_var = model(batch, pretrained_emb=emb)
                y_true = batch.y.to(device).view(-1)
                loss = (
                    gaussian_nll(mu, log_var, y_true).mean()
                    if (model.heteroscedastic and log_var is not None)
                    else F.mse_loss(mu, y_true)
                )
                if torch.isfinite(loss):
                    val_total += loss.item() * batch.num_graphs
                    n_graphs += batch.num_graphs

        val_loss = val_total / max(1, n_graphs)
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        sched.step()
        if wait >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# ---------------------------------------------------------------------------
# MC-Dropout stochastic prediction
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_with_mc_dropout(
    model: BayesianGNN,
    data_loader: DataLoader,
    device: str,
    T: int = 150,
    progress_desc: str | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """T stochastic forward passes with model.train() (dropout active).

    Returns (mean_mu, unc_dict) where unc_dict has keys:
      aleatoric_var, epistemic_var, total_var, mutual_info
    """
    model.train()
    all_means: list[np.ndarray] = []
    all_ale: list[np.ndarray] | None = [] if model.heteroscedastic else None
    it = (
        _tqdm(range(int(T)), desc=progress_desc, leave=False)
        if progress_desc
        else range(int(T))
    )
    for _ in it:
        run_mu: list[float] = []
        run_ale: list[float] | None = [] if model.heteroscedastic else None
        for batch in data_loader:
            batch = batch.to(device, non_blocking=True)
            emb = (
                batch.pretrained_emb.to(device, non_blocking=True)
                if (model.use_pretrained and hasattr(batch, "pretrained_emb"))
                else None
            )
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                mu, log_var = model(batch, pretrained_emb=emb)
            mu = torch.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
            run_mu.extend(mu.detach().cpu().numpy().tolist())
            if model.heteroscedastic and log_var is not None and run_ale is not None:
                log_var = torch.nan_to_num(log_var, nan=0.0, posinf=5.0, neginf=-10.0)
                run_ale.extend(torch.exp(log_var.detach()).cpu().numpy().tolist())
        all_means.append(np.array(run_mu, dtype=np.float64))
        if model.heteroscedastic and all_ale is not None and run_ale is not None:
            all_ale.append(np.array(run_ale, dtype=np.float64))

    all_means_arr = np.stack(all_means, axis=0)
    all_means_arr = np.nan_to_num(all_means_arr, nan=0.0, posinf=0.0, neginf=0.0)
    mean_mu = all_means_arr.mean(axis=0)
    epistemic_var = all_means_arr.var(axis=0)

    if model.heteroscedastic and all_ale is not None and len(all_ale) > 0:
        all_ale_arr = np.stack(all_ale, axis=0)
        all_ale_arr = np.nan_to_num(all_ale_arr, nan=1e-3, posinf=1e3, neginf=1e-3)
        aleatoric_var = all_ale_arr.mean(axis=0)
    else:
        aleatoric_var = np.zeros_like(mean_mu)

    mean_mu = np.nan_to_num(mean_mu, nan=0.0, posinf=0.0, neginf=0.0)
    epistemic_var = np.nan_to_num(epistemic_var, nan=0.0, posinf=1e3, neginf=0.0)
    aleatoric_var = np.nan_to_num(aleatoric_var, nan=1e-3, posinf=1e3, neginf=1e-3)
    total_var = np.nan_to_num(
        epistemic_var + aleatoric_var, nan=1e-3, posinf=1e3, neginf=1e-3
    )
    eps = 1e-12
    mi = (
        0.5 * np.log1p(epistemic_var / np.maximum(aleatoric_var, eps))
        if np.any(aleatoric_var > 0)
        else np.zeros_like(mean_mu)
    )
    mi = np.nan_to_num(mi, nan=0.0, posinf=0.0, neginf=0.0)
    return mean_mu, dict(
        aleatoric_var=aleatoric_var,
        epistemic_var=epistemic_var,
        total_var=total_var,
        mutual_info=mi,
    )


@torch.no_grad()
def mc_sample_matrix(
    model: BayesianGNN,
    data_loader: DataLoader,
    device: str,
    T: int = 64,
    progress_desc: str | None = None,
) -> np.ndarray:
    """T MC passes returning raw (T, N) matrix of means — used by covdrop/batchbald."""
    model.train()
    all_runs: list[np.ndarray] = []
    it = (
        _tqdm(range(int(T)), desc=progress_desc, leave=False)
        if progress_desc
        else range(int(T))
    )
    for _ in it:
        run_mu: list[float] = []
        for batch in data_loader:
            batch = batch.to(device, non_blocking=True)
            emb = (
                batch.pretrained_emb.to(device, non_blocking=True)
                if (model.use_pretrained and hasattr(batch, "pretrained_emb"))
                else None
            )
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                mu, _ = model(batch, pretrained_emb=emb)
            mu = torch.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
            run_mu.extend(mu.detach().cpu().numpy().tolist())
        all_runs.append(np.array(run_mu, dtype=np.float64))
    out = np.stack(all_runs, axis=0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def get_graph_embeddings(
    model: BayesianGNN,
    data_loader: DataLoader,
    device: str,
    kind: str = "g_x",
) -> np.ndarray:
    """Extract deterministic graph or concatenated embeddings for acquisition."""

    model.eval()
    embs: list[np.ndarray] = []
    for batch in data_loader:
        batch = batch.to(device, non_blocking=True)
        emb = (
            batch.pretrained_emb.to(device, non_blocking=True)
            if (model.use_pretrained and hasattr(batch, "pretrained_emb"))
            else None
        )
        with torch.cuda.amp.autocast(enabled=(device == "cuda")):
            g_x, h = model.encode(batch, pretrained_emb=emb, return_h=True)
        arr = g_x if kind == "g_x" else h
        embs.append(arr.detach().cpu().numpy())
    return np.concatenate(embs, axis=0) if embs else np.empty((0,))


# ---------------------------------------------------------------------------
# Calibration — picp_original_mondrian (most endpoints) and ctau_mondrian (efflux)
# ---------------------------------------------------------------------------

def _coverage_original(
    y_raw: np.ndarray,
    mean_t: np.ndarray,
    std_t: np.ndarray,
    transformer: Any,
    c: float,
) -> float:
    std_t = np.maximum(std_t, 1e-12)
    lower = transformer.inverse(mean_t - c * std_t)
    upper = transformer.inverse(mean_t + c * std_t)
    return float(np.mean((y_raw >= lower) & (y_raw <= upper))) if len(y_raw) else 0.0


def _solve_c_bisect(
    y_raw: np.ndarray,
    mean_t: np.ndarray,
    std_t: np.ndarray,
    transformer: Any,
    target: float,
    c_lo: float,
    c_hi: float,
    max_iter: int = 50,
    tol: float = 1e-3,
) -> float:
    clo, chi = float(c_lo), float(c_hi)
    cmid = 0.5 * (clo + chi)
    for _ in range(int(max_iter)):
        cmid = 0.5 * (clo + chi)
        cov = _coverage_original(y_raw, mean_t, std_t, transformer, cmid)
        if abs(cov - target) <= tol:
            break
        if cov < target:
            clo = cmid
        else:
            chi = cmid
    return float(cmid)


def fit_calibrator_original_mondrian(
    y_raw: np.ndarray,
    mean_t: np.ndarray,
    std_t: np.ndarray,
    transformer: Any,
    target: float,
    bins: int = 4,
    min_bin: int = 12,
    c_lo: float = 1e-3,
    c_hi: float = 32.0,
) -> dict:
    """Fit original-unit Mondrian conformal scale factors by validation uncertainty."""

    std_t = np.maximum(std_t, 1e-12)
    edges = np.array(
        np.quantile(std_t, np.linspace(0, 1, int(bins) + 1)), dtype=np.float64
    )
    cs, ok = [], True
    for b in range(int(bins)):
        lo, hi = edges[b], edges[b + 1]
        idx = (
            np.where((std_t >= lo) & (std_t < hi))[0]
            if b < int(bins) - 1
            else np.where((std_t >= lo) & (std_t <= hi))[0]
        )
        if len(idx) < int(min_bin):
            ok = False
            break
        cs.append(
            float(
                _solve_c_bisect(
                    y_raw[idx], mean_t[idx], std_t[idx], transformer, target, c_lo, c_hi
                )
            )
        )
    if ok:
        return {
            "mode": "mondrian_c",
            "edges": edges,
            "c_bins": np.array(cs, dtype=np.float64),
        }
    c = _solve_c_bisect(y_raw, mean_t, std_t, transformer, target, c_lo, c_hi)
    return {"mode": "global_c", "c": float(c)}


def fit_calibrator_original_global(
    y_raw: np.ndarray,
    mean_t: np.ndarray,
    std_t: np.ndarray,
    transformer: Any,
    target: float,
    c_lo: float,
    c_hi: float,
) -> dict:
    """Fit a single original-unit conformal scale factor on validation data."""

    c = _solve_c_bisect(y_raw, mean_t, std_t, transformer, target, c_lo, c_hi)
    return {"mode": "global_c", "c": c}


def apply_calibrator_bounds(
    mean_t: np.ndarray,
    total_var: np.ndarray,
    calibrator: dict,
    cfg: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply calibrator to return (lower_t, upper_t, interval_var_t).

    Handles picp modes (global_c, mondrian_c) and ctau modes
    (global_ctau, mondrian_ctau) for endpoint-specific calibration.
    """
    std_t = np.sqrt(np.maximum(total_var, 1e-12))
    mode = str(calibrator.get("mode", "scalar_scale"))

    if mode == "global_c":
        c = float(calibrator["c"])
        return (
            mean_t - c * std_t,
            mean_t + c * std_t,
            (c ** 2) * np.maximum(total_var, 1e-12),
        )
    if mode == "mondrian_c":
        edges = calibrator["edges"]
        c_bins = calibrator["c_bins"]
        c_vec = np.zeros_like(std_t)
        for b in range(len(c_bins)):
            lo, hi = edges[b], edges[b + 1]
            m = (
                (std_t >= lo) & (std_t < hi)
                if b < len(c_bins) - 1
                else (std_t >= lo) & (std_t <= hi)
            )
            c_vec[m] = c_bins[b]
        return (
            mean_t - c_vec * std_t,
            mean_t + c_vec * std_t,
            (c_vec ** 2) * np.maximum(total_var, 1e-12),
        )
    if mode == "global_ctau":
        c = float(calibrator.get("c", 1.0))
        tau = float(calibrator.get("tau", 0.0))
        half = np.sqrt((c * std_t) ** 2 + tau ** 2)
        half = np.nan_to_num(half, nan=1.0)
        half = np.maximum(half, 1e-12)
        return mean_t - half, mean_t + half, half * half
    if mode == "mondrian_ctau":
        edges = np.asarray(calibrator["edges"], dtype=np.float64)
        c_bins = np.asarray(calibrator["c_bins"], dtype=np.float64)
        tau_bins = np.asarray(calibrator["tau_bins"], dtype=np.float64)
        default_c = float(np.nanmedian(c_bins)) if np.isfinite(c_bins).any() else 1.0
        default_tau = float(np.nanmedian(tau_bins)) if np.isfinite(tau_bins).any() else 0.0
        c_vec = np.full_like(std_t, default_c)
        tau_vec = np.full_like(std_t, default_tau)
        for b in range(len(c_bins)):
            lo, hi = edges[b], edges[b + 1]
            m = (
                (std_t >= lo) & (std_t < hi)
                if b < len(c_bins) - 1
                else (std_t >= lo) & (std_t <= hi)
            )
            c_vec[m] = c_bins[b]
            tau_vec[m] = tau_bins[b]
        c_vec = np.maximum(np.nan_to_num(c_vec, nan=default_c), 1e-6)
        tau_vec = np.maximum(np.nan_to_num(tau_vec, nan=default_tau), 0.0)
        half = np.sqrt((c_vec * std_t) ** 2 + tau_vec ** 2)
        half = np.nan_to_num(half, nan=1.0)
        half = np.maximum(half, 1e-12)
        return mean_t - half, mean_t + half, half * half
    # scalar_scale fallback
    scale = float(calibrator.get("scale", 1.0))
    var_t = scale * np.maximum(total_var, 1e-12)
    std2 = np.sqrt(var_t)
    return mean_t - std2, mean_t + std2, var_t


# --- ctau calibration (Caco-2 Permeability Efflux only) ---

def _finite_conformal_q_level(n: int, target: float) -> float:
    n = int(max(1, n))
    target = float(np.clip(target, 0.0, 0.999999))
    return float(min(1.0, math.ceil((n + 1) * target) / n))


def _quantile_higher(a: np.ndarray, q: float) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    q = float(np.clip(q, 0.0, 1.0))
    try:
        return float(np.quantile(a, q, method="higher"))
    except TypeError:
        return float(np.quantile(a, q, interpolation="higher"))


def fit_calibrator_ctau_global(
    y_raw: np.ndarray,
    mean_t: np.ndarray,
    std_t: np.ndarray,
    transformer: Any,
    target: float,
    cfg: dict,
) -> dict:
    """Fit global CT-tau calibration for skewed transformed-target intervals."""

    y_raw = np.asarray(y_raw, dtype=np.float64).reshape(-1)
    std_t = np.maximum(np.asarray(std_t, dtype=np.float64).reshape(-1), 1e-12)
    y_t = transformer.transform(y_raw)
    abs_resid = np.abs(y_t - mean_t)
    m = np.isfinite(abs_resid) & np.isfinite(std_t) & (std_t > 0)
    if not np.any(m):
        return {"mode": "global_ctau", "c": 1.0, "tau": 0.0}
    abs_r, std_m = abs_resid[m], std_t[m]
    ratio = abs_r / (std_m + 1e-12)
    qlvl = _finite_conformal_q_level(len(ratio), target)
    c = _quantile_higher(ratio, qlvl)
    if not np.isfinite(c) or c <= 0:
        c = 1.0
    need = np.sqrt(np.maximum(0.0, abs_r ** 2 - (c * std_m) ** 2))
    qlvl2 = _finite_conformal_q_level(len(need), target)
    tau = _quantile_higher(need, qlvl2)
    if not np.isfinite(tau) or tau < 0:
        tau = 0.0
    safety = float(cfg.get("calib_safety_mult", 1.0))
    return {"mode": "global_ctau", "c": float(c * safety), "tau": float(tau * safety)}


def fit_calibrator_ctau_mondrian(
    y_raw: np.ndarray,
    mean_t: np.ndarray,
    std_t: np.ndarray,
    transformer: Any,
    target: float,
    cfg: dict,
    bins: int = 4,
    min_bin: int = 12,
) -> dict:
    """Fit Mondrian CT-tau calibration, falling back to global CT-tau when sparse."""

    y_raw = np.asarray(y_raw, dtype=np.float64).reshape(-1)
    std_t = np.maximum(np.asarray(std_t, dtype=np.float64).reshape(-1), 1e-12)
    y_t = transformer.transform(y_raw)
    abs_resid = np.abs(y_t - mean_t)
    m = np.isfinite(abs_resid) & np.isfinite(std_t) & (std_t > 0)
    if not np.any(m):
        return fit_calibrator_ctau_global(y_raw, mean_t, std_t, transformer, target, cfg)
    std_m, abs_r_m = std_t[m], abs_resid[m]
    bins = int(max(2, bins))
    edges = np.array(np.quantile(std_m, np.linspace(0, 1, bins + 1)), dtype=np.float64)
    edges = np.maximum.accumulate(edges)
    cs: list[float] = []
    taus: list[float] = []
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        idx = (
            np.where((std_m >= lo) & (std_m < hi))[0]
            if b < bins - 1
            else np.where((std_m >= lo) & (std_m <= hi))[0]
        )
        if len(idx) < int(min_bin):
            return fit_calibrator_ctau_global(y_raw, mean_t, std_t, transformer, target, cfg)
        abs_r_b, s_b = abs_r_m[idx], std_m[idx]
        ratio = abs_r_b / (s_b + 1e-12)
        qlvl = _finite_conformal_q_level(len(ratio), target)
        c_b = _quantile_higher(ratio, qlvl)
        if not np.isfinite(c_b) or c_b <= 0:
            c_b = 1.0
        need = np.sqrt(np.maximum(0.0, abs_r_b ** 2 - (c_b * s_b) ** 2))
        qlvl2 = _finite_conformal_q_level(len(need), target)
        tau_b = _quantile_higher(need, qlvl2)
        if not np.isfinite(tau_b) or tau_b < 0:
            tau_b = 0.0
        cs.append(float(c_b))
        taus.append(float(tau_b))
    safety = float(cfg.get("calib_safety_mult", 1.0))
    return {
        "mode": "mondrian_ctau",
        "edges": edges,
        "c_bins": (np.array(cs, dtype=np.float64) * safety),
        "tau_bins": (np.array(taus, dtype=np.float64) * safety),
    }


def fit_calibrator(
    y_val_raw: np.ndarray,
    mean_val: np.ndarray,
    total_var_val: np.ndarray,
    transformer: Any,
    cfg: dict,
    calibration_mode: str,
) -> dict:
    """Dispatch calibration to the right function based on calibration_mode."""
    std_val = np.sqrt(np.maximum(total_var_val, 1e-12))
    val_target = min(0.999, float(cfg.get("target_coverage", 0.95)) + float(cfg.get("calib_val_margin", 0.0)))
    c_lo = float(cfg.get("c_lo", 1e-3))
    c_hi = float(cfg.get("c_hi", 32.0))
    calib_bins = int(cfg.get("calib_bins", 4))
    calib_min_bin = int(cfg.get("calib_min_bin", 12))

    if calibration_mode == "picp_original_mondrian":
        return fit_calibrator_original_mondrian(
            y_val_raw, mean_val, std_val, transformer, val_target,
            bins=calib_bins, min_bin=calib_min_bin, c_lo=c_lo, c_hi=c_hi,
        )
    if calibration_mode == "picp_original":
        return fit_calibrator_original_global(
            y_val_raw, mean_val, std_val, transformer, val_target, c_lo=c_lo, c_hi=c_hi,
        )
    if calibration_mode in ("ctau_mondrian", "ctau"):
        return fit_calibrator_ctau_mondrian(
            y_val_raw, mean_val, std_val, transformer, val_target, cfg,
            bins=calib_bins, min_bin=calib_min_bin,
        )
    if calibration_mode == "ctau_global":
        return fit_calibrator_ctau_global(y_val_raw, mean_val, std_val, transformer, val_target, cfg)
    # Fallback: scalar_scale identity
    return {"mode": "scalar_scale", "scale": 1.0}


# ---------------------------------------------------------------------------
# Acquisition — covdrop (Cholesky greedy), kmeanspp, coreset
# ---------------------------------------------------------------------------

def select_batch_covdrop(Sigma: np.ndarray, k: int, jitter: float = 1e-12) -> list[int]:
    """Greedy covariance batch selection (Cholesky). Source: mc-logd.py."""
    N = Sigma.shape[0]
    k = min(int(k), N)
    diag = np.clip(np.diag(Sigma), jitter, None)
    Sigma = Sigma.copy()
    for i in range(N):
        if Sigma[i, i] < jitter:
            Sigma[i, i] = diag[i]
    first = int(np.argmax(np.diag(Sigma)))
    selected = [first]
    remaining = [i for i in range(N) if i != first]
    sigma11 = float(max(Sigma[first, first], jitter))
    L = np.array([[math.sqrt(sigma11)]], dtype=np.float64)
    while len(selected) < k and remaining:
        best_j, best_sigma_cond = None, -1.0
        for j in remaining:
            s_jj = float(Sigma[j, j])
            cross = Sigma[np.ix_(selected, [j])].reshape(-1)
            v = np.linalg.solve(L, cross)
            sigma_cond = s_jj - float(np.dot(v, v))
            if sigma_cond <= jitter:
                sigma_cond = jitter
            if sigma_cond > best_sigma_cond:
                best_sigma_cond, best_j = sigma_cond, j
        if best_j is None:
            break
        selected.append(best_j)
        remaining.remove(best_j)
        cross = Sigma[np.ix_(selected[:-1], [best_j])].reshape(-1)
        v = np.linalg.solve(L, cross)
        sigma_cond = max(float(Sigma[best_j, best_j] - np.dot(v, v)), jitter)
        k_old = L.shape[0]
        L_new = np.zeros((k_old + 1, k_old + 1), dtype=np.float64)
        L_new[:k_old, :k_old] = L
        L_new[k_old, :k_old] = v
        L_new[k_old, k_old] = math.sqrt(sigma_cond)
        L = L_new
    return selected


def select_kmeanspp(X: np.ndarray, k: int, rng: np.random.Generator, eps: float = 1e-12) -> list[int]:
    """Greedy k-means++ on embedding matrix X. Source: mc-logd.py."""
    X = np.asarray(X, dtype=np.float64)
    N = int(X.shape[0])
    k = min(int(k), N)
    if N == 0 or k <= 0:
        return []
    norms = np.sum(X * X, axis=1)
    first = int(np.argmax(norms))
    selected = [first]
    diff = X - X[first]
    d2 = np.sum(diff * diff, axis=1)
    d2[first] = 0.0
    for _ in range(1, k):
        s = float(np.sum(d2))
        if not np.isfinite(s) or s <= eps:
            j = int(rng.integers(0, N))
        else:
            p = d2 / s
            j = int(rng.choice(N, p=p))
        selected.append(j)
        diff = X - X[j]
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
    """Greedy coreset (max-min-distance). Source: mc-logd.py."""
    N = int(pool_emb.shape[0])
    k = min(int(k), N)
    if N == 0 or k <= 0:
        return []
    if labeled_emb is not None and labeled_emb.shape[0] > 0:
        min_dists = np.full(N, np.inf, dtype=np.float64)
        for i in range(N):
            diff = labeled_emb - pool_emb[i]
            min_dists[i] = float(np.min(np.sqrt(np.sum(diff * diff, axis=1) + eps)))
    else:
        min_dists = np.zeros(N, dtype=np.float64)
    selected: list[int] = []
    selected_mask = np.zeros(N, dtype=bool)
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

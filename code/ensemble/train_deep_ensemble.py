#!/usr/bin/env python3
"""Deep Ensemble member model, deterministic training, and deterministic inference.

Architecture mirrors BayesianGNN from code/mc-dropout/mc-*.py.  The class is
renamed EnsembleGNN to make the inference contract explicit:

  Training:   model.train()  — dropout is ACTIVE (regularization only)
  Inference:  model.eval() + torch.no_grad()  — dropout is INACTIVE

Never call model.train() during ensemble inference.  That is MC-Dropout
behavior and would violate the Deep Ensemble protocol.

Warm-start invariant (matches MC-Dropout per-member):
  - Each member is cold-started from its deterministic seed before round 0.
  - Each member independently warm-starts across AL rounds: the best-val
    checkpoint from member m, round r is the starting point for member m,
    round r+1.
  - Members never share weights or state.
  - Each member gets a fresh optimizer each AL round (same as MC-Dropout).
  - The GradScaler for each member is preserved across rounds (created once,
    reused per-member, same as MC-Dropout).

Source reference: code/mc-dropout/mc-logd.py (BayesianGNN, train_model,
predict_with_mc_dropout, make_loader, make_scheduler).
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, GlobalAttention, global_mean_pool
from torch_geometric.nn.norm import GraphNorm

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    def _tqdm(it: Any, **kw: Any) -> Any:  # type: ignore[misc]
        return it

from final_protocol import member_seeds_for_experiment

# Feature dimensions — must match mc-dropout scripts exactly.
PRETRAINED_DIM = 768
FP_DIM = 2048
RD_DIM = 9
AUX_DIM = 2057  # FP_DIM + RD_DIM
ATOM_SIZES = [119, 9, 11, 12, 9, 5, 9, 2, 2]
BOND_SIZES = [27, 6, 2]


# ---------------------------------------------------------------------------
# Seed helpers
# ---------------------------------------------------------------------------

def _seed_worker(worker_id: int) -> None:
    ws = torch.initial_seed() % (2**32)
    np.random.seed(ws)
    random.seed(ws)


def set_member_seeds(seed: int) -> None:
    """Seed Python random, NumPy, PyTorch CPU, and CUDA for one member."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Atom / Bond encoders (identical to mc-dropout scripts)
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

    def __init__(
        self, sizes: list[int], dims: tuple[int, ...] = (16, 8, 2)
    ) -> None:
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(s, d) for s, d in zip(sizes, dims)])
        self.out_dim = int(np.sum(dims))

    def forward(self, e_idx: torch.Tensor) -> torch.Tensor:
        return torch.cat([emb(e_idx[:, i]) for i, emb in enumerate(self.embs)], dim=1)


# ---------------------------------------------------------------------------
# EnsembleGNN — same architecture as BayesianGNN; inference contract differs
# ---------------------------------------------------------------------------

class EnsembleGNN(nn.Module):
    """Deep Ensemble member GNN.

    Architecture is identical to BayesianGNN in code/mc-dropout/mc-*.py.
    Renamed to make clear that inference uses eval() mode (dropout INACTIVE).

    The ``dropout`` layer exists as training regularization only.  Any code
    that calls model.train() during inference is wrong for this backend.
    Use predict_member_deterministic() for inference.
    """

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
    ) -> None:
        super().__init__()
        self.use_pretrained = use_pretrained
        self.aux_dim = aux_dim
        self.heteroscedastic = heteroscedastic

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
        self.att_pool = GlobalAttention(nn.Sequential(nn.Linear(hidden_dim, 1)))
        final_in = hidden_dim + aux_dim + (pretrained_dim if use_pretrained else 0)
        self.mu_head = nn.Sequential(
            nn.Linear(final_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1, bias=False),
        )
        self.logvar_head: nn.Module | None = (
            nn.Sequential(
                nn.Linear(final_in, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_dim, 1, bias=False),
            )
            if heteroscedastic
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
        self,
        data: Any,
        g_x: torch.Tensor,
        pretrained_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
        self,
        data: Any,
        pretrained_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        g_x = self._trunk(data)
        h = self._feat_concat(data, g_x, pretrained_emb)
        mu = self.mu_head(h).view(-1)
        mu = torch.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
        if self.heteroscedastic and self.logvar_head is not None:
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
        g_x = self._trunk(data)
        if return_h:
            return g_x, self._feat_concat(data, g_x, pretrained_emb)
        return g_x, None


# ---------------------------------------------------------------------------
# Loss, scheduler, loader helpers
# ---------------------------------------------------------------------------

def gaussian_nll(
    mu: torch.Tensor, log_var: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Return per-example Gaussian negative log likelihood in transformed space."""

    inv_var = torch.exp(-log_var)
    return 0.5 * (inv_var * (y - mu) ** 2 + log_var)


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    num_epochs: int,
    warmup_frac: float = 0.12,
    min_lr: float = 8e-6,
) -> Any:
    """Build the warmup-plus-cosine learning-rate schedule used by each member."""

    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

    warm = max(1, int(num_epochs * warmup_frac))
    cosine = max(1, num_epochs - warm)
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
    """Create a deterministic torch-geometric DataLoader for member training."""

    workers = int(workers)
    kw: dict[str, Any] = dict(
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


# ---------------------------------------------------------------------------
# Deterministic member training
# ---------------------------------------------------------------------------

def train_member(
    model: EnsembleGNN,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    num_epochs: int = 120,
    patience: int = 15,
    desc: str = "train",
    grad_clip: float = 1.0,
    scaler: Any = None,
) -> EnsembleGNN:
    """Train one ensemble member; return the best-val-checkpoint model.

    Matches train_model() in mc-dropout/mc-*.py exactly.  Warm-start across
    AL rounds is achieved by the caller retaining the model object and passing
    it to subsequent calls; the best-val checkpoint from this call becomes the
    warm start for the next round.

    The scaler should be created once per member before round 0 and reused
    across rounds (same as MC-Dropout).  If None, a new scaler is created
    (will not persist across rounds).
    """
    if scaler is None:
        scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    best_val = float("inf")
    best_state: dict | None = None
    wait = 0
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
                if model.heteroscedastic and log_var is not None:
                    loss = gaussian_nll(mu, log_var, y_true).mean()
                else:
                    loss = F.mse_loss(mu, y_true)
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if grad_clip is not None and float(grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            scaler.step(optimizer)
            scaler.update()

        model.eval()
        val_total = 0.0
        n_graphs = 0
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
                if model.heteroscedastic and log_var is not None:
                    loss = gaussian_nll(mu, log_var, y_true).mean()
                else:
                    loss = F.mse_loss(mu, y_true)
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
# Deterministic inference — the core Deep Ensemble invariant
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_member_deterministic(
    model: EnsembleGNN,
    data_loader: DataLoader,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict with one ensemble member in deterministic eval() mode.

    Invariant: model.eval() is called here; nn.Dropout layers are INACTIVE.
    Never calls model.train() during inference — that is MC-Dropout behavior.

    Returns (mu_array, log_var_array) in transformed target space.
    log_var_array is zeros if the model is not heteroscedastic.
    """
    model.eval()
    mu_list: list[float] = []
    log_var_list: list[float] = []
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
        mu_list.extend(mu.cpu().numpy().tolist())
        if model.heteroscedastic and log_var is not None:
            log_var = torch.nan_to_num(log_var, nan=0.0, posinf=5.0, neginf=-10.0)
            log_var_list.extend(log_var.cpu().numpy().tolist())
        else:
            log_var_list.extend([0.0] * int(batch.num_graphs))
    return (
        np.array(mu_list, dtype=np.float64),
        np.array(log_var_list, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Deterministic embedding extraction — for badge/coreset acquisition
# ---------------------------------------------------------------------------

@torch.no_grad()
def embed_member_deterministic(
    model: EnsembleGNN,
    data_loader: DataLoader,
    device: str,
) -> np.ndarray:
    """Extract graph-level trunk embeddings from one member in eval() mode.

    Returns attention-pooled trunk output g_x, shape (N, hidden_dim).
    Dropout is INACTIVE (eval() mode). Never calls model.train().
    Used by badge and coreset acquisition to build the shared embedding space.
    """
    model.eval()
    embs: list[np.ndarray] = []
    for batch in data_loader:
        batch = batch.to(device, non_blocking=True)
        g_x, _ = model.encode(batch)
        embs.append(g_x.cpu().float().numpy())
    return np.concatenate(embs, axis=0) if embs else np.zeros((0, 256), dtype=np.float32)


# ---------------------------------------------------------------------------
# Ensemble construction helpers
# ---------------------------------------------------------------------------

def build_member_model(
    cfg: dict[str, Any], device: str, member_seed_val: int
) -> EnsembleGNN:
    """Create and seed one fresh ensemble member."""
    set_member_seeds(member_seed_val)
    model = EnsembleGNN(
        hidden_dim=int(cfg["hidden_dim"]),
        gnn_layers=int(cfg["gnn_layers"]),
        dropout_rate=float(cfg["dropout"]),
        use_pretrained=bool(cfg.get("use_pretrained", False)),
        pretrained_dim=PRETRAINED_DIM if cfg.get("use_pretrained", False) else 0,
        atom_emb_dim=16,
        bond_emb_dims=(16, 8, 2),
        aux_dim=AUX_DIM,
        heteroscedastic=bool(cfg.get("heteroscedastic", True)),
    ).to(device)
    if cfg.get("compile_model", False) and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
        except Exception:
            pass
    return model


def build_ensemble_members(
    cfg: dict[str, Any],
    device: str,
    experiment_seed: int,
) -> list[tuple[EnsembleGNN, int]]:
    """Create M fresh ensemble members, each seeded deterministically.

    Returns list of (model, member_seed) tuples; members are freshly
    initialized and ready for round-0 training.  Callers are responsible
    for training and for preserving member state across AL rounds.

    Does NOT bootstrap-resample the labeled set (protocol default).
    """
    M = int(cfg["ensemble_size"])
    seeds = member_seeds_for_experiment(experiment_seed, M)
    members: list[tuple[EnsembleGNN, int]] = []
    for m in range(M):
        ms = int(seeds[m])
        model = build_member_model(cfg, device, ms)
        members.append((model, ms))
    return members


def make_member_optimizer(
    model: EnsembleGNN, cfg: dict[str, Any]
) -> torch.optim.Optimizer:
    """Create a fresh optimizer for one member.

    Called fresh each AL round (same schedule as MC-Dropout): the model
    weights carry forward (warm-start), but the optimizer state resets.
    """
    opt_name = str(cfg.get("optimizer", "adam")).lower()
    if opt_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]),
        )
    return torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )


def make_member_scalers(ensemble_size: int, device: str) -> list[Any]:
    """Create one GradScaler per member; preserve across AL rounds."""
    return [
        torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
        for _ in range(int(ensemble_size))
    ]


# ---------------------------------------------------------------------------
# Checkpoint helpers for warm-start across AL rounds
# ---------------------------------------------------------------------------

def save_member_checkpoint(model: EnsembleGNN, path: str | Path) -> None:
    """Save a member's state dict for warm-start resumption."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, str(path))


def load_member_checkpoint(model: EnsembleGNN, path: str | Path) -> EnsembleGNN:
    """Load a member's saved state dict (warm-start from previous round)."""
    try:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(str(path), map_location="cpu")
    model.load_state_dict(state)
    return model

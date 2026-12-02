#!/usr/bin/env python3
"""Create separately namespaced initial-set variants for Task 9.

The train/validation/test partitions are copied byte-for-byte in tabular content
from the locked cluster split root. Only train-pool initialization columns and
initial_labeled.csv are replaced. Selection never receives target values:

* uniform_random: seeded sampling without replacement;
* ecfp_kcenter: seeded first center, then greedy farthest-first traversal under
  ECFP4/Tanimoto distance, with train_pool_idx resolving exact ties.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from shared_splits import parse_seeds, resolve_endpoint_specs, split_artifact_paths

REGIMES = ("uniform_random", "ecfp_kcenter")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def initialization_seed(seed: int, regime: str) -> int:
    offsets = {"uniform_random": 190_001, "ecfp_kcenter": 290_001}
    return int(seed) * 1_000_003 + offsets[regime]


def uniform_random_indices(pool_indices: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Select without replacement using indices only (no labels)."""
    indices = np.asarray(pool_indices, dtype=np.int64)
    if not 0 < size < len(indices):
        raise ValueError(f"initial size must be in [1, n-1], got size={size}, n={len(indices)}")
    rng = np.random.default_rng(seed)
    return indices[rng.choice(len(indices), size=size, replace=False)]


def smiles_fingerprints(smiles: list[str]):
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    fps = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"RDKit could not parse SMILES {smi!r}")
        fps.append(generator.GetFingerprint(mol))
    return fps


def ecfp_kcenter_indices(
    pool_indices: np.ndarray,
    smiles: list[str],
    size: int,
    seed: int,
) -> np.ndarray:
    """Greedy seeded k-center under Tanimoto distance, without target values."""
    indices = np.asarray(pool_indices, dtype=np.int64)
    if len(indices) != len(smiles):
        raise ValueError("pool_indices and smiles length mismatch")
    if not 0 < size < len(indices):
        raise ValueError(f"initial size must be in [1, n-1], got size={size}, n={len(indices)}")
    fps = smiles_fingerprints(smiles)
    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, len(indices)))
    selected_positions = [first]
    selected_mask = np.zeros(len(indices), dtype=bool)
    selected_mask[first] = True
    min_distance = 1.0 - np.asarray(
        DataStructs.BulkTanimotoSimilarity(fps[first], fps), dtype=np.float64
    )
    min_distance[first] = -np.inf
    for _ in range(1, size):
        best_distance = np.max(min_distance[~selected_mask])
        candidates = np.flatnonzero((~selected_mask) & np.isclose(
            min_distance, best_distance, rtol=0.0, atol=1e-15
        ))
        # Stable tie-breaking is independent of input row ordering.
        pos = int(candidates[np.argmin(indices[candidates])])
        selected_positions.append(pos)
        selected_mask[pos] = True
        distance = 1.0 - np.asarray(
            DataStructs.BulkTanimotoSimilarity(fps[pos], fps), dtype=np.float64
        )
        min_distance = np.minimum(min_distance, distance)
        min_distance[selected_mask] = -np.inf
    return indices[np.asarray(selected_positions, dtype=np.int64)]


def make_variant(source_root: Path, out_root: Path, split_mode: str, endpoint: str, seed: int, regime: str):
    source = split_artifact_paths(source_root, split_mode, seed, endpoint)
    destination = split_artifact_paths(out_root, split_mode, seed, endpoint)
    missing = [str(path) for path in source.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing source artifacts: {missing}")
    if any(path.exists() for path in destination.values()):
        raise FileExistsError(
            f"Destination exists for endpoint={endpoint}, seed={seed}, regime={regime}; "
            "use a new root or --overwrite"
        )

    train_pool = pd.read_csv(source["train_pool"])
    with source["metadata"].open() as handle:
        metadata = json.load(handle)
    initial_size = int(metadata["initial_labeled_size"])
    pool_indices = train_pool["train_pool_idx"].to_numpy(dtype=np.int64)
    init_seed = initialization_seed(seed, regime)
    if regime == "uniform_random":
        selected = uniform_random_indices(pool_indices, initial_size, init_seed)
        algorithm = "numpy_default_rng_sample_without_replacement"
    elif regime == "ecfp_kcenter":
        selected = ecfp_kcenter_indices(
            pool_indices, train_pool["smiles"].astype(str).tolist(), initial_size, init_seed
        )
        algorithm = "seeded_first_center_then_greedy_ecfp4_tanimoto_farthest_first"
    else:
        raise ValueError(f"Unknown regime {regime!r}")

    selected_rank = {int(idx): rank for rank, idx in enumerate(selected)}
    remaining = [int(idx) for idx in pool_indices if int(idx) not in selected_rank]
    pool_rank = {idx: rank for rank, idx in enumerate(remaining)}
    variant_pool = train_pool.copy()
    variant_pool["initial_labeled"] = variant_pool["train_pool_idx"].map(
        lambda idx: int(int(idx) in selected_rank)
    )
    variant_pool["initial_order"] = variant_pool["train_pool_idx"].map(selected_rank).fillna("")
    variant_pool["pool_order"] = variant_pool["train_pool_idx"].map(pool_rank).fillna("")
    initial = variant_pool.loc[variant_pool.initial_labeled == 1].copy()
    initial["_rank"] = initial["train_pool_idx"].map(selected_rank)
    initial = initial.sort_values("_rank").drop(columns="_rank").reset_index(drop=True)

    destination["metadata"].parent.mkdir(parents=True, exist_ok=True)
    variant_pool.to_csv(destination["train_pool"], index=False)
    initial.to_csv(destination["initial_labeled"], index=False)
    # Preserve partition tables exactly, including row order and serialization.
    shutil.copyfile(source["validation"], destination["validation"])
    shutil.copyfile(source["test"], destination["test"])

    variant_meta = dict(metadata)
    variant_meta.update({
        "initialization_ablation": True,
        "initialization_regime": regime,
        "initialization_algorithm": algorithm,
        "initialization_seed": init_seed,
        "initialization_uses_target_labels": False,
        "source_locked_split_root": str(source_root.resolve()),
        "source_locked_artifact_sha256": {
            key: sha256(path) for key, path in source.items()
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split_artifact_paths": {key: str(path) for key, path in destination.items()},
    })
    with destination["metadata"].open("w") as handle:
        json.dump(variant_meta, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return {
        "regime": regime, "endpoint": endpoint, "seed": seed,
        "initial_size": len(initial), "train_pool_size": len(variant_pool),
        "path": str(destination["metadata"].parent),
    }


def validate_variant(source_root: Path, out_root: Path, split_mode: str, endpoint: str, seed: int, regime: str):
    source = split_artifact_paths(source_root, split_mode, seed, endpoint)
    dest = split_artifact_paths(out_root, split_mode, seed, endpoint)
    src_pool, dst_pool = pd.read_csv(source["train_pool"]), pd.read_csv(dest["train_pool"])
    immutable = ["train_pool_idx", "source_idx", "smiles", "y_true", "cluster_id"]
    pd.testing.assert_frame_equal(src_pool[immutable], dst_pool[immutable], check_dtype=False)
    if sha256(source["validation"]) != sha256(dest["validation"]):
        raise AssertionError("validation.csv differs from locked source")
    if sha256(source["test"]) != sha256(dest["test"]):
        raise AssertionError("test.csv differs from locked source")
    initial = pd.read_csv(dest["initial_labeled"])
    if len(initial) != int(src_pool.initial_labeled.sum()):
        raise AssertionError("initial-set size changed")
    if initial.train_pool_idx.nunique() != len(initial):
        raise AssertionError("duplicate initial indices")
    if not set(initial.train_pool_idx).issubset(set(dst_pool.train_pool_idx)):
        raise AssertionError("initial set is not a train-pool subset")
    with dest["metadata"].open() as handle:
        metadata = json.load(handle)
    if metadata.get("initialization_uses_target_labels") is not False:
        raise AssertionError("metadata does not disclose label-free initialization")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_root", default="outputs_splits_final")
    parser.add_argument("--out_base", default="outputs_splits_initialization_ablation")
    parser.add_argument("--split_mode", default="cluster")
    parser.add_argument("--endpoints", default="KSOL,HLM CLint,Caco-2 Permeability Efflux")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--regimes", default=",".join(REGIMES))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    source_root = Path(args.source_root)
    regimes = [x.strip() for x in args.regimes.split(",") if x.strip()]
    endpoints = [spec.label for spec in resolve_endpoint_specs(args.endpoints)]
    seeds = parse_seeds(args.seeds)
    rows = []
    for regime in regimes:
        if regime not in REGIMES:
            raise ValueError(f"Unknown regime {regime!r}; choose from {REGIMES}")
        out_root = Path(args.out_base) / regime
        for endpoint in endpoints:
            for seed in seeds:
                destination = split_artifact_paths(out_root, args.split_mode, seed, endpoint)
                if args.overwrite and destination["metadata"].parent.exists():
                    shutil.rmtree(destination["metadata"].parent)
                row = make_variant(source_root, out_root, args.split_mode, endpoint, seed, regime)
                validate_variant(source_root, out_root, args.split_mode, endpoint, seed, regime)
                rows.append(row)
                print(f"[written] {row}", flush=True)
    manifest = Path(args.out_base) / "initialization_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(manifest, index=False)
    print(f"[done] variants={len(rows)} manifest={manifest}", flush=True)


if __name__ == "__main__":
    main()

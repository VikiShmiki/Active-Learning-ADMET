#!/usr/bin/env python3
"""Measure chemical separation of the three similarity-study partitions.

All diagnostics use structure alone. The primary overlap diagnostic is each
test molecule's maximum ECFP4 Tanimoto similarity to the full train pool.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import DataStructs

from make_initialization_ablation_splits import smiles_fingerprints
from shared_splits import bemis_murcko_groups, parse_seeds, resolve_endpoint_specs, split_artifact_paths


def diagnose(root: Path, mode: str, endpoint: str, seed: int) -> dict:
    paths = split_artifact_paths(root, mode, seed, endpoint)
    train = pd.read_csv(paths["train_pool"])
    val = pd.read_csv(paths["validation"])
    test = pd.read_csv(paths["test"])
    train_fps = smiles_fingerprints(train.smiles.astype(str).tolist())
    test_fps = smiles_fingerprints(test.smiles.astype(str).tolist())
    nearest = np.asarray([
        max(DataStructs.BulkTanimotoSimilarity(fp, train_fps)) for fp in test_fps
    ], dtype=float)
    _, train_scaffolds = bemis_murcko_groups(train.smiles.astype(str).tolist())
    _, val_scaffolds = bemis_murcko_groups(val.smiles.astype(str).tolist())
    _, test_scaffolds = bemis_murcko_groups(test.smiles.astype(str).tolist())
    train_scaffolds = set(train_scaffolds)
    val_scaffolds = set(val_scaffolds)
    test_scaffolds = set(test_scaffolds)
    return {
        "split_mode": mode, "endpoint": endpoint, "seed": seed,
        "train_pool_size": len(train), "validation_size": len(val), "test_size": len(test),
        "test_nearest_train_tanimoto_mean": float(nearest.mean()),
        "test_nearest_train_tanimoto_median": float(np.median(nearest)),
        "test_nearest_train_tanimoto_p10": float(np.quantile(nearest, 0.10)),
        "test_nearest_train_tanimoto_p90": float(np.quantile(nearest, 0.90)),
        "test_fraction_nearest_ge_0_7": float(np.mean(nearest >= 0.7)),
        "test_fraction_nearest_ge_0_8": float(np.mean(nearest >= 0.8)),
        "test_fraction_nearest_ge_0_9": float(np.mean(nearest >= 0.9)),
        "test_scaffold_count": len(test_scaffolds),
        "test_scaffold_overlap_train_fraction": len(test_scaffolds & train_scaffolds) / len(test_scaffolds),
        "test_scaffold_overlap_validation_fraction": len(test_scaffolds & val_scaffolds) / len(test_scaffolds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split_root", default="outputs_splits_similarity")
    parser.add_argument("--out_csv", default="analysis/similarity_study/chemical_overlap.csv")
    parser.add_argument("--endpoints", default="KSOL,HLM CLint,Caco-2 Permeability Efflux")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    args = parser.parse_args()
    root = Path(args.split_root)
    rows = []
    for spec in resolve_endpoint_specs(args.endpoints):
        for seed in parse_seeds(args.seeds):
            for mode in ("random", "scaffold", "cluster"):
                row = diagnose(root, mode, spec.label, seed)
                rows.append(row)
                print(f"[overlap] {mode} {spec.label} seed={seed} median={row['test_nearest_train_tanimoto_median']:.3f}", flush=True)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[done] {len(rows)} cells; {out}")


if __name__ == "__main__":
    main()

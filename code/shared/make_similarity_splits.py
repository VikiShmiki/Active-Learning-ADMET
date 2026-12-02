#!/usr/bin/env python3
"""Build label-free random/scaffold/cluster splits for the shift study.

The cluster partition is copied from the locked benchmark, then given the same
uniform, label-free initial-set rule used for the two new partitions. Existing
locked artifacts are never modified. All three regimes live under a new root.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from make_initialization_ablation_splits import make_variant, validate_variant
from shared_splits import (
    bemis_murcko_groups,
    make_split_tables,
    parse_seeds,
    resolve_endpoint_specs,
    split_artifact_paths,
    write_split_artifacts,
)

MODES = ("random", "scaffold", "cluster")


def locked_endpoint_frame(locked_root: Path, endpoint: str, seed: int) -> pd.DataFrame:
    """Reassemble the exact endpoint population from its locked split bundle."""

    paths = split_artifact_paths(locked_root, "cluster", seed, endpoint)
    parts = [pd.read_csv(paths[key]) for key in ("train_pool", "validation", "test")]
    frame = pd.concat(parts, ignore_index=True)[["source_idx", "smiles", "y_true", "cluster_id"]]
    if frame.source_idx.duplicated().any() or frame.smiles.duplicated().any():
        raise AssertionError(f"Locked source contains duplicate molecules: {endpoint}/seed{seed}")
    return (frame.sort_values("source_idx")
            .rename(columns={"smiles": "SMILES", "y_true": endpoint,
                             "cluster_id": "_locked_cluster_id"})
            .set_index("source_idx"))


def validate_bundle(root: Path, mode: str, seed: int, endpoint: str) -> dict:
    paths = split_artifact_paths(root, mode, seed, endpoint)
    pool = pd.read_csv(paths["train_pool"])
    val = pd.read_csv(paths["validation"])
    test = pd.read_csv(paths["test"])
    initial = pd.read_csv(paths["initial_labeled"])
    metadata = json.loads(paths["metadata"].read_text())
    partitions = [set(df.source_idx.astype(int)) for df in (pool, val, test)]
    if any(partitions[i] & partitions[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise AssertionError(f"Overlapping source indices: {mode}/{endpoint}/seed{seed}")
    if len(set().union(*partitions)) != sum(map(len, partitions)):
        raise AssertionError("Duplicate source indices")
    if len(initial) != 200 or int(pool.initial_labeled.sum()) != 200:
        raise AssertionError(f"Initial label budget is not 200: {mode}/{endpoint}/seed{seed}")
    if set(initial.train_pool_idx) != set(pool.loc[pool.initial_labeled == 1, "train_pool_idx"]):
        raise AssertionError("Initial set differs from train-pool flags")
    if len(pool) - len(initial) < 48 * 10:
        raise AssertionError("Insufficient acquisition pool for ten full rounds")
    if mode == "scaffold":
        scaffold_sets = []
        for part in (pool, val, test):
            _, keys = bemis_murcko_groups(part.smiles.astype(str).tolist())
            scaffold_sets.append(set(keys))
        if any(scaffold_sets[i] & scaffold_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise AssertionError("Scaffold appears in more than one partition")
    if mode == "cluster":
        groups = [set(df.cluster_id.astype(int)) for df in (pool, val, test)]
        if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise AssertionError("Fingerprint cluster appears in more than one partition")
    return {
        "split_mode": mode, "endpoint": endpoint, "seed": seed,
        "train_pool_size": len(pool), "validation_size": len(val),
        "test_size": len(test), "initial_size": len(initial),
        "total_size": len(pool) + len(val) + len(test),
        "initialization_uses_target_labels": metadata.get("initialization_uses_target_labels"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locked_root", default="outputs_splits_final")
    parser.add_argument("--out_root", default="outputs_splits_similarity")
    parser.add_argument("--endpoints", default="KSOL,HLM CLint,Caco-2 Permeability Efflux")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--modes", default=",".join(MODES))
    args = parser.parse_args()
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    if not modes or any(mode not in MODES for mode in modes):
        parser.error(f"--modes must be a comma-separated subset of {MODES}")
    out_root = Path(args.out_root)
    specs = resolve_endpoint_specs(args.endpoints)
    seeds = parse_seeds(args.seeds)
    rows = []
    for spec in specs:
        for seed in seeds:
            for mode in modes:
                paths = split_artifact_paths(out_root, mode, seed, spec.label)
                present = [path.exists() for path in paths.values()]
                if any(present) and not all(present):
                    raise FileExistsError(f"Partial bundle exists: {paths['metadata'].parent}")
                if not all(present):
                    if mode == "cluster":
                        make_variant(Path(args.locked_root), out_root, mode, spec.label, seed, "uniform_random")
                        validate_variant(Path(args.locked_root), out_root, mode, spec.label, seed, "uniform_random")
                        metadata = json.loads(paths["metadata"].read_text())
                        metadata["similarity_study"] = True
                        metadata["initialization_strategy"] = "uniform_random"
                        metadata["partition_uses_target_labels"] = False
                        paths["metadata"].write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
                    else:
                        dataset = locked_endpoint_frame(Path(args.locked_root), spec.label, seed)
                        tables = make_split_tables(dataset, spec, seed, split_mode=mode,
                                                   initialization_strategy="uniform_random")
                        tables["metadata"]["similarity_study"] = True
                        write_split_artifacts(tables, out_root, mode, seed, spec.label)
                row = validate_bundle(out_root, mode, seed, spec.label)
                if row["initialization_uses_target_labels"] is not False:
                    raise AssertionError(f"Initial selection used labels: {mode}/{spec.label}/seed{seed}")
                rows.append(row)
                print(f"[validated] {mode} {spec.label} seed={seed}", flush=True)
    manifest = out_root / "similarity_split_manifest.csv"
    frame = pd.DataFrame(rows)
    if frame.groupby(["endpoint", "seed"]).total_size.nunique().gt(1).any():
        raise AssertionError("Endpoint population differs between split regimes")
    frame.to_csv(manifest, index=False)
    print(f"[done] {len(rows)} bundles; {manifest}")


if __name__ == "__main__":
    main()

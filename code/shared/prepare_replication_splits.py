#!/usr/bin/env python3
"""Prepare a local independent regression assay for prospective ADMET runners."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from rdkit import Chem

from final_protocol import DEFAULT_INITIAL_SIZE
from shared_splits import make_split_tables, parse_seeds, resolve_endpoint_specs, write_split_artifacts


def canonicalize(smiles, source, *, isomeric=True):
    result = []
    for index, value in smiles.items():
        mol = Chem.MolFromSmiles(value) if isinstance(value, str) and value.strip() else None
        if mol is None:
            raise ValueError(f"{source}: invalid structure on data row {index + 1}")
        result.append(Chem.MolToSmiles(mol, isomericSmiles=isomeric))
    return pd.Series(result, index=smiles.index, dtype=str)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--endpoint", required=True, help="Assay-matched manuscript endpoint")
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--target-column", default="y_true")
    parser.add_argument("--dataset", required=True, help="Name and version of the independent dataset")
    parser.add_argument("--dataset-source", required=True, help="Archive URL or DOI for the release")
    parser.add_argument("--target-units", required=True, help="Units in the prepared input CSV")
    parser.add_argument("--overlap-reference", type=Path,
                        help="ExpansionRx reference CSV with a SMILES column")
    parser.add_argument("--split-mode", choices=["cluster", "scaffold", "random"], default="cluster")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()

    specs = resolve_endpoint_specs(args.endpoint)
    if len(specs) != 1 or specs[0].label == "MGMB":
        parser.error("--endpoint must name one of the eight paper endpoints")
    spec = specs[0]
    source_root = args.out_root.resolve()
    if source_root.exists():
        raise FileExistsError(f"Choose a fresh split root: {source_root}")

    frame = pd.read_csv(args.input, usecols=[args.smiles_column, args.target_column])
    labels = pd.to_numeric(frame[args.target_column], errors="raise")
    if not np.isfinite(labels).all():
        raise ValueError("Exclude unlabeled rows and resolve nonfinite labels before preparing splits")
    frame = pd.DataFrame({"SMILES": canonicalize(frame[args.smiles_column], args.input),
                          spec.label: labels})
    conflicts = frame.groupby("SMILES")[spec.label].nunique().gt(1)
    if conflicts.any():
        raise ValueError(f"Resolve replicate labels for {int(conflicts.sum())} duplicate structures")
    rows = len(frame)
    frame = frame.drop_duplicates(subset="SMILES")
    duplicates = rows - len(frame)
    overlap = None
    if args.overlap_reference:
        reference = pd.read_csv(args.overlap_reference, usecols=["SMILES"])
        reference_keys = set(canonicalize(reference.SMILES, args.overlap_reference, isomeric=False))
        keys = canonicalize(frame.SMILES, args.input, isomeric=False)
        excluded = keys.isin(reference_keys)
        overlap = dict(excluded_rows=int(excluded.sum()), reference_rows=len(reference),
                       reference_sha256=checksum(args.overlap_reference),
                       identity="canonical non-isomeric SMILES")
        frame = frame.loc[~excluded]
    frame = frame.reset_index(drop=True)
    audit = dict(dataset=args.dataset, source=args.dataset_source, endpoint=spec.label,
                 target_units=args.target_units, source_target_column=args.target_column,
                 input_sha256=checksum(args.input), input_rows=rows, exact_duplicates=duplicates,
                 overlap=overlap, retained_rows=len(frame))
    seeds = parse_seeds(args.seeds)
    source_root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".replication-", dir=source_root.parent) as tmp:
        staged = Path(tmp) / "splits"
        for seed in seeds:
            bundle = make_split_tables(frame, spec, seed, split_mode=args.split_mode,
                                       initialization_strategy="uniform_random")
            meta = bundle["metadata"]
            if meta["split_mode"] != args.split_mode or meta["train_pool_size"] <= DEFAULT_INITIAL_SIZE:
                raise ValueError(f"Seed {seed} cannot support the requested split and 200-label start")
            meta.update(dataset=args.dataset, dataset_train=args.dataset_source,
                        dataset_teaser=None, replication=audit)
            paths = write_split_artifacts(bundle, staged, args.split_mode, seed, spec.label)
            metadata = json.loads(paths["metadata"].read_text())
            metadata["split_artifact_paths"] = {
                key: str(source_root / path.relative_to(staged)) for key, path in paths.items()
            }
            paths["metadata"].write_text(json.dumps(metadata, indent=2) + "\n")
            print(f"{spec.label} seed={seed}: train {meta['train_pool_size']}, "
                  f"validation {meta['validation_size']}, test {meta['test_size']}")
        (staged / "replication_input.json").write_text(json.dumps(audit, indent=2) + "\n")
        staged.rename(source_root)
    print(f"Published {len(seeds)} initial-label splits in {source_root}")


if __name__ == "__main__":
    main()

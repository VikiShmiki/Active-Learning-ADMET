#!/usr/bin/env python3
"""Shared immutable split artifacts for the final ADMET benchmark.

The default cluster path preserves the original benchmark split semantics.
The additional random and scaffold paths support label-free sensitivity
studies. This module only builds and loads backend-neutral split files.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from final_protocol import (
    CLUSTER_ALGORITHM,
    CLUSTER_MAX_K,
    CLUSTER_MIN_K,
    CLUSTER_SEED,
    DATASET_NAME,
    DATASET_TEASER,
    DATASET_TRAIN,
    DEFAULT_ACQ_SIZE,
    DEFAULT_CALIB_BINS,
    DEFAULT_CALIB_MIN_BIN,
    DEFAULT_MAX_ROUNDS,
    DEFAULT_MC_PASSES_ACQ,
    DEFAULT_MC_PASSES_EVAL,
    DEFAULT_SEEDS,
    DEFAULT_SPLIT_MODE,
    DEFAULT_TARGET_COVERAGE,
    ENDPOINT_SPECS,
    FP_BITS,
    FP_CHIRALITY,
    FP_RADIUS,
    FP_TYPE,
    FINAL_SPLIT_ROOT,
    MAIN_ACQ_METHODS,
    SVD_DIM,
    TASK_TYPE,
    TEST_FRAC,
    VAL_FRAC,
    EndpointSpec,
)


def _parse_csv_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def parse_seeds(raw: str | None) -> list[int]:
    """Parse a comma-separated seed list, defaulting to the locked seed range."""

    if not raw:
        return list(DEFAULT_SEEDS)
    seeds: list[int] = []
    for part in _parse_csv_list(raw):
        seeds.append(int(part))
    return seeds


def _norm_key(value: str) -> str:
    return "".join(ch.lower() for ch in str(value) if ch.isalnum())


def endpoint_specs_by_label() -> dict[str, EndpointSpec]:
    """Map normalized endpoint labels and aliases to EndpointSpec objects."""

    out: dict[str, EndpointSpec] = {}
    for spec in ENDPOINT_SPECS:
        out[_norm_key(spec.label)] = spec
        for alias in spec.aliases:
            out[_norm_key(alias)] = spec
    return out


def resolve_endpoint_specs(raw: str | None) -> list[EndpointSpec]:
    """Resolve CLI endpoint text into de-duplicated EndpointSpec objects."""

    if not raw or raw.strip().lower() == "all":
        return list(ENDPOINT_SPECS)
    by_label = endpoint_specs_by_label()
    specs: list[EndpointSpec] = []
    seen: set[str] = set()
    for item in _parse_csv_list(raw):
        key = _norm_key(item)
        if key not in by_label:
            valid = ", ".join(spec.label for spec in ENDPOINT_SPECS)
            raise KeyError(f"Unknown endpoint '{item}'. Known endpoints: {valid}")
        spec = by_label[key]
        if spec.label not in seen:
            specs.append(spec)
            seen.add(spec.label)
    return specs


def _require_generation_deps():
    import numpy as np
    import pandas as pd
    from rdkit import Chem, DataStructs
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit.Chem import rdFingerprintGenerator as rfg
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.model_selection import StratifiedShuffleSplit

    return {
        "np": np,
        "pd": pd,
        "Chem": Chem,
        "DataStructs": DataStructs,
        "MurckoScaffold": MurckoScaffold,
        "rfg": rfg,
        "MiniBatchKMeans": MiniBatchKMeans,
        "TruncatedSVD": TruncatedSVD,
        "StratifiedShuffleSplit": StratifiedShuffleSplit,
    }


def _git_commit_if_available() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            check=False,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    if res.returncode != 0:
        return None
    commit = res.stdout.strip()
    return commit or None


def load_openadmet_dataframe():
    """Load and de-duplicate the OpenADMET train and teaser tables by SMILES."""

    deps = _require_generation_deps()
    pd = deps["pd"]
    from datasets import load_dataset
    df_train = load_dataset(DATASET_TRAIN)["train"].to_pandas()
    df_teaser = load_dataset(DATASET_TEASER)["teaser"].to_pandas()
    return (
        pd.concat([df_train, df_teaser], ignore_index=True)
        .drop_duplicates(subset="SMILES")
        .reset_index(drop=True)
    )


def find_endpoint_column(df, spec: EndpointSpec) -> str:
    """Find the dataset column corresponding to an endpoint specification."""

    columns = list(df.columns)
    candidates = [
        spec.label,
        *spec.aliases,
        spec.label.replace("->", "→"),
        spec.label.replace("→", "->"),
        spec.label.replace("->", "to"),
        spec.label.replace(" ", "_"),
        spec.label.replace(" ", ""),
        spec.label.upper(),
        spec.label.lower(),
        f"{spec.label}_Unbound",
        f"{spec.label}_unbound",
        f"{spec.label} Unbound",
        f"{spec.label} (Unbound)",
        f"{spec.label}_(Unbound)",
        f"{spec.label}_(unbound)",
        f"{spec.label}_fraction_unbound",
    ]
    for candidate in candidates:
        if candidate in columns:
            return candidate
    norm_map = {_norm_key(col): col for col in columns}
    for candidate in candidates:
        key = _norm_key(candidate)
        if key in norm_map:
            return norm_map[key]
    target = _norm_key(spec.label)
    alias_targets = [_norm_key(alias) for alias in spec.aliases]
    for col in columns:
        col_key = _norm_key(col)
        if target in col_key or any(alias_key in col_key for alias_key in alias_targets):
            return col
    raise KeyError(f"Could not find a {spec.label}-like column. Available columns: {columns[:80]} ...")


def regression_bins(y, n_bins: int = 10):
    """Build quantile-style bins for stratified regression splitting."""

    deps = _require_generation_deps()
    np = deps["np"]
    y = np.asarray(y, dtype=np.float64)
    unique = np.unique(y)
    nb = min(n_bins, max(2, len(unique)))
    qs = np.linspace(0, 1, nb + 1)
    cuts = np.unique(np.quantile(y, qs))
    if len(cuts) < 3:
        cuts = np.array([y.min() - 1e-8, y.mean(), y.max() + 1e-8], dtype=np.float64)
    return np.digitize(y, cuts[1:-1])


def smiles_to_ecfp_bits(smiles: str):
    """Return an ECFP bit vector for a SMILES string, or zeros if parsing fails."""

    deps = _require_generation_deps()
    np = deps["np"]
    Chem = deps["Chem"]
    DataStructs = deps["DataStructs"]
    rfg = deps["rfg"]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(FP_BITS, dtype=np.float32)
    gen = rfg.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS, includeChirality=FP_CHIRALITY)
    bv = gen.GetFingerprint(mol)
    arr = np.zeros((FP_BITS,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(bv, arr)
    return arr.astype(np.float32)


def build_cluster_labels_from_fps(fp_bits_matrix):
    """Cluster ECFP fingerprints for the locked cluster split protocol."""

    deps = _require_generation_deps()
    np = deps["np"]
    MiniBatchKMeans = deps["MiniBatchKMeans"]
    TruncatedSVD = deps["TruncatedSVD"]
    n = int(fp_bits_matrix.shape[0])
    if n <= 1:
        return np.zeros((n,), dtype=np.int64), 1, 0
    k = int(np.clip(int(np.sqrt(n)), CLUSTER_MIN_K, CLUSTER_MAX_K))
    svd_dim_eff = int(min(SVD_DIM, fp_bits_matrix.shape[1] - 1, n - 1))
    x = fp_bits_matrix.astype(np.float32)
    if svd_dim_eff >= 2:
        x_reduced = TruncatedSVD(n_components=svd_dim_eff, random_state=CLUSTER_SEED).fit_transform(x)
    else:
        x_reduced = x
    km = MiniBatchKMeans(n_clusters=k, random_state=CLUSTER_SEED, batch_size=4096, n_init=10)
    return km.fit_predict(x_reduced).astype(np.int64), k, svd_dim_eff


def bemis_murcko_groups(smiles):
    """Group ring systems by canonical Bemis--Murcko scaffold, without labels.

    Acyclic molecules have no Murcko scaffold; each distinct canonical molecule
    receives its own group instead of placing all acyclic compounds together.
    """

    deps = _require_generation_deps()
    Chem = deps["Chem"]
    MurckoScaffold = deps["MurckoScaffold"]
    keys = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"Cannot make a scaffold from invalid SMILES {smi!r}")
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        keys.append(scaffold or f"acyclic:{Chem.MolToSmiles(mol, canonical=True)}")
    unique = {key: i for i, key in enumerate(sorted(set(keys)))}
    return deps["np"].array([unique[key] for key in keys], dtype=deps["np"].int64), keys


def group_split_indices(groups, n_test_target: int, n_val_target: int, seed: int):
    """Assign whole structural groups to train, validation, and test splits."""

    deps = _require_generation_deps()
    np = deps["np"]
    groups = np.asarray(groups, dtype=np.int64)
    n = int(groups.shape[0])
    if n == 0:
        return None
    rng = np.random.default_rng(int(seed))
    unique_groups = np.unique(groups)
    sizes = {int(group): int(np.sum(groups == group)) for group in unique_groups}
    group_order = [int(group) for group in unique_groups]
    rng.shuffle(group_order)
    test_groups: set[int] = set()
    val_groups: set[int] = set()
    n_test = 0
    n_val = 0
    for group in group_order:
        size = sizes[group]
        if n_test < n_test_target:
            test_groups.add(group)
            n_test += size
        elif n_val < n_val_target:
            val_groups.add(group)
            n_val += size
    train_groups = set(group_order) - test_groups - val_groups
    idx_test = np.where(np.isin(groups, list(test_groups)))[0]
    idx_val = np.where(np.isin(groups, list(val_groups)))[0]
    idx_train = np.where(np.isin(groups, list(train_groups)))[0]
    if len(idx_train) == 0 or len(idx_val) == 0 or len(idx_test) == 0:
        return None
    return idx_train, idx_val, idx_test


def effective_initial_size(spec: EndpointSpec, n_train_pool: int, acq_size: int, max_rounds: int) -> int:
    """Return the endpoint-specific initial labeled size after pool safeguards."""

    deps = _require_generation_deps()
    np = deps["np"]
    n = int(n_train_pool)
    if n <= 1:
        return max(1, n)
    if spec.effective_initial_rule != "mgmb_reserved_pool":
        return min(int(spec.initial_size), n)
    acq_size = max(1, int(acq_size))
    max_rounds = max(1, int(max_rounds))
    del max_rounds
    reserve_target = max(acq_size * 2, int(0.10 * n))
    floor_init = min(64, n - 1)
    reserve_target = min(reserve_target, max(1, n - floor_init))
    init_eff = min(int(spec.initial_size), n - reserve_target)
    init_eff = int(np.clip(init_eff, 1, n - 1))
    init_eff = max(floor_init, init_eff) if n > 64 else init_eff
    init_eff = min(init_eff, n - 1)
    return max(1, int(init_eff))


def _artifact_dir(out_root: str | os.PathLike[str], split_mode: str, seed: int, endpoint: str) -> Path:
    return Path(out_root) / split_mode / f"seed{int(seed)}" / endpoint


def split_artifact_paths(out_root: str | os.PathLike[str], split_mode: str, seed: int, endpoint: str) -> dict[str, Path]:
    """Return the expected split artifact paths for one seed and endpoint."""

    base = _artifact_dir(out_root, split_mode, seed, endpoint)
    return {
        "train_pool": base / "train_pool.csv",
        "validation": base / "validation.csv",
        "test": base / "test.csv",
        "initial_labeled": base / "initial_labeled.csv",
        "metadata": base / "split_meta.json",
    }


def artifacts_exist(out_root: str | os.PathLike[str], split_mode: str, seed: int, endpoint: str) -> bool:
    """Check whether the full immutable split artifact set is present."""

    return all(path.exists() for path in split_artifact_paths(out_root, split_mode, seed, endpoint).values())


def make_split_tables(
    df,
    spec: EndpointSpec,
    seed: int,
    split_mode: str = DEFAULT_SPLIT_MODE,
    acq_size: int = DEFAULT_ACQ_SIZE,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    initialization_strategy: str = "target_stratified",
):
    """Construct train-pool, validation, test, initial-label, and metadata tables."""

    deps = _require_generation_deps()
    np = deps["np"]
    pd = deps["pd"]
    StratifiedShuffleSplit = deps["StratifiedShuffleSplit"]
    if split_mode not in {"cluster", "scaffold", "random"}:
        raise ValueError(f"Unsupported split_mode {split_mode!r}")
    if initialization_strategy not in {"target_stratified", "uniform_random"}:
        raise ValueError(f"Unsupported initialization_strategy {initialization_strategy!r}")

    target_col = find_endpoint_column(df, spec)
    endpoint_df = df.loc[~df[target_col].isna(), ["SMILES", target_col]].copy()
    endpoint_df["source_idx"] = endpoint_df.index.astype(int)
    endpoint_df = endpoint_df.reset_index(drop=True)
    smiles = endpoint_df["SMILES"].to_numpy()
    labels = endpoint_df[target_col].to_numpy(dtype=np.float64)
    source_idx = endpoint_df["source_idx"].to_numpy(dtype=np.int64)
    n = len(smiles)
    if n < 5:
        raise ValueError(f"Endpoint {spec.label} has too few labeled rows for splitting: {n}")

    if "_locked_cluster_id" in df.columns:
        groups = df.loc[~df[target_col].isna(), "_locked_cluster_id"].to_numpy(dtype=np.int64)
        cluster_count = len(np.unique(groups))
        svd_dim_eff = SVD_DIM
        cluster_provenance = "locked_split_artifacts"
    else:
        all_smiles = sorted(set(smiles.tolist()))
        fp_matrix = np.stack([smiles_to_ecfp_bits(smi) for smi in all_smiles])
        cluster_labels, cluster_count, svd_dim_eff = build_cluster_labels_from_fps(fp_matrix)
        smiles_to_cluster = {smi: int(cluster_labels[i]) for i, smi in enumerate(all_smiles)}
        groups = np.array([smiles_to_cluster.get(smi, -1) for smi in smiles], dtype=np.int64)
        cluster_provenance = "computed"
    scaffold_groups = None
    scaffold_keys = None
    if split_mode == "scaffold":
        scaffold_groups, scaffold_keys = bemis_murcko_groups(smiles)

    n_test = max(1, int(TEST_FRAC * n))
    n_val = max(1, int(VAL_FRAC * n))
    actual_split_mode = split_mode
    if split_mode == "cluster":
        idxs = group_split_indices(groups, n_test_target=n_test, n_val_target=n_val, seed=seed)
        if idxs is None:
            actual_split_mode = "random"
        else:
            idx_train, idx_val, idx_test = idxs
    elif split_mode == "scaffold":
        idxs = group_split_indices(scaffold_groups, n_test_target=n_test, n_val_target=n_val, seed=seed)
        if idxs is None:
            raise ValueError(f"Cannot form three nonempty scaffold partitions for {spec.label}, seed={seed}")
        idx_train, idx_val, idx_test = idxs
    if actual_split_mode == "random":
        # Deliberately ignore target values: stratifying on all endpoint labels
        # would use held-out labels to decide the evaluation partition.
        permuted = np.random.default_rng(int(seed)).permutation(n)
        idx_test = permuted[:n_test]
        idx_val = permuted[n_test:n_test + n_val]
        idx_train = permuted[n_test + n_val:]

    train_smiles = smiles[idx_train]
    train_labels = labels[idx_train]
    train_source_idx = source_idx[idx_train]
    train_clusters = groups[idx_train]
    init_size = effective_initial_size(spec, len(train_smiles), acq_size, max_rounds)
    if initialization_strategy == "uniform_random":
        init_seed = int(seed) * 1_000_003 + 190_001
        all_idx = np.arange(len(train_smiles))
        init_idx = np.random.default_rng(init_seed).choice(all_idx, size=init_size, replace=False)
        pool_idx = all_idx[~np.isin(all_idx, init_idx)]
    else:
        try:
            bins_train = regression_bins(train_labels, n_bins=12)
            splitter = StratifiedShuffleSplit(n_splits=1, train_size=int(init_size), random_state=int(seed))
            init_idx, pool_idx = next(splitter.split(np.arange(len(train_smiles)), bins_train))
        except Exception:
            all_idx = np.arange(len(train_smiles))
            np.random.default_rng(int(seed)).shuffle(all_idx)
            k = min(int(init_size), len(all_idx))
            init_idx, pool_idx = all_idx[:k], all_idx[k:]
    if (
        spec.effective_initial_rule == "mgmb_reserved_pool"
        and len(pool_idx) == 0
        and len(init_idx) > 1
    ):
        pool_idx = init_idx[-1:]
        init_idx = init_idx[:-1]

    initial_order = {int(idx): rank for rank, idx in enumerate(init_idx)}
    pool_order = {int(idx): rank for rank, idx in enumerate(pool_idx)}
    train_rows = []
    for train_pool_idx, (smi, y, src, cluster_id) in enumerate(
        zip(train_smiles, train_labels, train_source_idx, train_clusters)
    ):
        train_rows.append(
            {
                "train_pool_idx": int(train_pool_idx),
                "source_idx": int(src),
                "smiles": smi,
                "y_true": float(y),
                "cluster_id": int(cluster_id),
                "initial_labeled": int(train_pool_idx in initial_order),
                "initial_order": initial_order.get(int(train_pool_idx), ""),
                "pool_order": pool_order.get(int(train_pool_idx), ""),
            }
        )
    train_pool_df = pd.DataFrame(train_rows)
    initial_labeled_df = (
        train_pool_df.loc[train_pool_df["initial_labeled"].astype(int) == 1]
        .sort_values("initial_order")
        .reset_index(drop=True)
    )

    validation_df = pd.DataFrame(
        {
            "validation_idx": np.arange(len(idx_val), dtype=np.int64),
            "source_idx": source_idx[idx_val].astype(np.int64),
            "smiles": smiles[idx_val],
            "y_true": labels[idx_val].astype(np.float64),
            "cluster_id": groups[idx_val].astype(np.int64),
        }
    )
    test_df = pd.DataFrame(
        {
            "test_idx": np.arange(len(idx_test), dtype=np.int64),
            "source_idx": source_idx[idx_test].astype(np.int64),
            "smiles": smiles[idx_test],
            "y_true": labels[idx_test].astype(np.float64),
            "cluster_id": groups[idx_test].astype(np.int64),
        }
    )
    metadata = {
        "dataset": DATASET_NAME,
        "dataset_train": DATASET_TRAIN,
        "dataset_teaser": DATASET_TEASER,
        "endpoint": spec.label,
        "target_col": target_col,
        "seed": int(seed),
        "split_mode": actual_split_mode,
        "requested_split_mode": split_mode,
        "split_algorithm": {"random": "seeded_uniform_permutation", "scaffold": "bemis_murcko_whole_group", "cluster": "ecfp4_svd64_minibatchkmeans_whole_group"}[actual_split_mode],
        "partition_uses_target_labels": False,
        "initialization_strategy": initialization_strategy,
        "initialization_uses_target_labels": initialization_strategy == "target_stratified",
        "initialization_seed": int(seed) * 1_000_003 + 190_001 if initialization_strategy == "uniform_random" else int(seed),
        "scaffold_group_count": len(set(scaffold_keys)) if scaffold_keys is not None else None,
        "scaffold_acyclic_singleton_rule": split_mode == "scaffold",
        "task_type": TASK_TYPE,
        "fingerprint_type": FP_TYPE,
        "fingerprint_bits": FP_BITS,
        "fingerprint_radius": FP_RADIUS,
        "fingerprint_chirality": FP_CHIRALITY,
        "svd_dim": SVD_DIM,
        "svd_dim_effective": int(svd_dim_eff),
        "cluster_algorithm": CLUSTER_ALGORITHM,
        "cluster_seed": CLUSTER_SEED,
        "cluster_count": int(cluster_count),
        "cluster_provenance": cluster_provenance,
        "cluster_min_k": CLUSTER_MIN_K,
        "cluster_max_k": CLUSTER_MAX_K,
        "cluster_scope": "endpoint_nonmissing_smiles",
        "train_pool_size": int(len(train_pool_df)),
        "validation_size": int(len(validation_df)),
        "test_size": int(len(test_df)),
        "initial_labeled_size": int(len(initial_labeled_df)),
        "initial_labeled_size_requested": int(spec.initial_size),
        "effective_initial_rule": spec.effective_initial_rule,
        "val_frac": VAL_FRAC,
        "test_frac": TEST_FRAC,
        "acq_size": int(acq_size),
        "max_rounds": int(max_rounds),
        "target_transform": spec.target_transform,
        "calibration": spec.calibration,
        "target_coverage": DEFAULT_TARGET_COVERAGE,
        "calib_bins": DEFAULT_CALIB_BINS,
        "calib_min_bin": DEFAULT_CALIB_MIN_BIN,
        "mc_passes_acq": DEFAULT_MC_PASSES_ACQ,
        "mc_passes_eval": DEFAULT_MC_PASSES_EVAL,
        "warm_start_or_cold_start": "warm_start",
        "main_acquisition_methods": list(MAIN_ACQ_METHODS),
        "backend_neutral": True,
        "source_mc_dropout_script": spec.script,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "code_version_or_git_commit_if_available": _git_commit_if_available(),
    }
    return {
        "train_pool": train_pool_df,
        "validation": validation_df,
        "test": test_df,
        "initial_labeled": initial_labeled_df,
        "metadata": metadata,
    }


def write_split_artifacts(
    tables: dict,
    out_root: str | os.PathLike[str],
    split_mode: str,
    seed: int,
    endpoint: str,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Write a complete split artifact bundle, refusing partial overwrites by default."""

    paths = split_artifact_paths(out_root, split_mode, seed, endpoint)
    existing = [path for path in paths.values() if path.exists()]
    if not overwrite and len(existing) == len(paths):
        return paths
    if not overwrite and existing:
        raise FileExistsError(
            "Refusing to overwrite partial split artifacts without --overwrite: "
            + ", ".join(str(path) for path in existing)
        )
    paths["metadata"].parent.mkdir(parents=True, exist_ok=True)
    tables["train_pool"].to_csv(paths["train_pool"], index=False)
    tables["validation"].to_csv(paths["validation"], index=False)
    tables["test"].to_csv(paths["test"], index=False)
    tables["initial_labeled"].to_csv(paths["initial_labeled"], index=False)
    metadata = dict(tables["metadata"])
    metadata["split_artifact_paths"] = {key: str(path) for key, path in paths.items()}
    with paths["metadata"].open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return paths


def load_split_artifacts(out_root: str | os.PathLike[str], split_mode: str, seed: int, endpoint: str) -> dict:
    """Load one immutable split bundle and derive the acquisition pool table."""

    import pandas as pd

    paths = split_artifact_paths(out_root, split_mode, seed, endpoint)
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing split artifacts: {missing}")
    train_pool = pd.read_csv(paths["train_pool"])
    validation = pd.read_csv(paths["validation"])
    test = pd.read_csv(paths["test"])
    initial_labeled = pd.read_csv(paths["initial_labeled"])
    with paths["metadata"].open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    pool = (
        train_pool.loc[train_pool["initial_labeled"].astype(int) == 0]
        .sort_values("pool_order")
        .reset_index(drop=True)
    )
    return {
        "train_pool": train_pool,
        "pool": pool,
        "validation": validation,
        "test": test,
        "initial_labeled": initial_labeled,
        "metadata": metadata,
        "paths": paths,
    }


def materialize_split_artifacts(
    endpoints: Iterable[EndpointSpec],
    seeds: Iterable[int],
    out_root: str | os.PathLike[str] = FINAL_SPLIT_ROOT,
    split_mode: str = DEFAULT_SPLIT_MODE,
    overwrite: bool = False,
    initialization_strategy: str = "target_stratified",
) -> list[dict[str, object]]:
    """Create or reuse split bundles for every requested endpoint and seed."""

    if split_mode not in {"cluster", "scaffold", "random"}:
        raise ValueError(f"Unsupported split_mode '{split_mode}'. Expected cluster, scaffold, or random.")
    df = None
    rows: list[dict[str, object]] = []
    for spec in endpoints:
        for seed in seeds:
            paths = split_artifact_paths(out_root, split_mode, int(seed), spec.label)
            if not overwrite and all(path.exists() for path in paths.values()):
                action = "loaded_existing"
                with paths["metadata"].open("r", encoding="utf-8") as handle:
                    metadata = json.load(handle)
            else:
                if df is None:
                    df = load_openadmet_dataframe()
                tables = make_split_tables(df, spec, int(seed), split_mode=split_mode,
                                           initialization_strategy=initialization_strategy)
                paths = write_split_artifacts(
                    tables,
                    out_root=out_root,
                    split_mode=split_mode,
                    seed=int(seed),
                    endpoint=spec.label,
                    overwrite=overwrite,
                )
                metadata = tables["metadata"]
                action = "written"
            rows.append(
                {
                    "action": action,
                    "endpoint": spec.label,
                    "seed": int(seed),
                    "split_mode": metadata.get("split_mode", split_mode),
                    "train_pool_size": int(metadata["train_pool_size"]),
                    "validation_size": int(metadata["validation_size"]),
                    "test_size": int(metadata["test_size"]),
                    "initial_labeled_size": int(metadata["initial_labeled_size"]),
                    "path": str(paths["metadata"].parent),
                }
            )
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for split artifact generation."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoints", default="all", help="Comma-separated endpoint labels, aliases, or 'all'.")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--split_mode", default=DEFAULT_SPLIT_MODE, choices=["cluster", "scaffold", "random"])
    parser.add_argument("--initialization_strategy", default="target_stratified",
                        choices=["target_stratified", "uniform_random"])
    parser.add_argument("--out_root", default=FINAL_SPLIT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list_endpoints", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for materializing backend-neutral split artifacts."""

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.list_endpoints:
        for spec in ENDPOINT_SPECS:
            print(spec.label, flush=True)
        return 0
    specs = resolve_endpoint_specs(args.endpoints)
    seeds = parse_seeds(args.seeds)
    rows = materialize_split_artifacts(
        endpoints=specs,
        seeds=seeds,
        out_root=args.out_root,
        split_mode=args.split_mode,
        overwrite=bool(args.overwrite),
        initialization_strategy=args.initialization_strategy,
    )
    for row in rows:
        print(
            "[{action}] endpoint={endpoint} seed={seed} split={split_mode} "
            "train={train_pool_size} val={validation_size} test={test_size} "
            "initial={initial_labeled_size} path={path}".format(**row),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

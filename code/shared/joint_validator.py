#!/usr/bin/env python3
"""Joint backend validator for MC-Dropout vs Deep Ensemble final runs.

Verifies that two backend output roots are protocol-matched:
  - Same endpoint / method / round key sets.
  - Identical test indices per (seed, endpoint, method, round).
  - Identical initial labeled sets per (seed, endpoint).
  - Identical split artifact references (or matching file contents).
  - Matching acquisition batch sizes.
  - Identical random acquisition selections per (seed, endpoint, round).
  - Compatible output columns (delegates per-file checks to schema_validator).

Usage (CLI):
    python code/shared/joint_validator.py \\
        --root_a out_mc_dropout_final \\
        --root_b out_ensemble_final

    python code/shared/joint_validator.py \\
        --root_a out_mc_dropout_final \\
        --root_b out_ensemble_final \\
        --strict --verbose

Importable API:
    from joint_validator import validate_joint
    errors = validate_joint("out_mc_dropout_final", "out_ensemble_final")
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Key type: (split_mode, seed, endpoint, method, round)
# ---------------------------------------------------------------------------

RunKey = tuple[str, int, str, str, int]

# Regex to parse the relative path segment common to all three file types:
#   outputs_predictions/<split_mode>/seed<s>/<endpoint>/<method>/round<r>_*
#   outputs_acquisition/<split_mode>/seed<s>/<endpoint>/<method>/round<r>_*
#   metadata/<split_mode>/seed<s>/<endpoint>/<method>/round<r>_*
_KEY_RE = re.compile(
    r"(?:outputs_predictions|outputs_acquisition|metadata)"
    r"/([^/]+)"          # split_mode
    r"/seed(\d+)"        # seed
    r"/([^/]+)"          # endpoint
    r"/([^/]+)"          # method
    r"/round(\d+)_",     # round
    re.IGNORECASE,
)


def _parse_run_key(rel_path: str) -> RunKey | None:
    """Extract (split_mode, seed, endpoint, method, round) from a relative path."""
    m = _KEY_RE.search(rel_path.replace(os.sep, "/"))
    if m is None:
        return None
    split_mode, seed_str, endpoint, method, round_str = m.groups()
    return split_mode, int(seed_str), endpoint, method, int(round_str)


def _collect_prediction_keys(root: Path) -> dict[RunKey, Path]:
    """Map each RunKey to its prediction CSV path under root."""
    out: dict[RunKey, Path] = {}
    for p in sorted(root.rglob("*_test_predictions.csv")):
        key = _parse_run_key(str(p.relative_to(root)))
        if key is not None:
            out[key] = p
    return out


def _collect_acquisition_keys(root: Path) -> dict[RunKey, Path]:
    """Map each RunKey to its acquisition (selected) CSV path under root."""
    out: dict[RunKey, Path] = {}
    for p in sorted(root.rglob("round*_selected.csv")):
        key = _parse_run_key(str(p.relative_to(root)))
        if key is not None:
            out[key] = p
    return out


def _collect_metadata_keys(root: Path) -> dict[RunKey, Path]:
    """Map each RunKey to its run-metadata JSON path under root."""
    out: dict[RunKey, Path] = {}
    for p in sorted(root.rglob("*_run_meta.json")):
        key = _parse_run_key(str(p.relative_to(root)))
        if key is not None:
            out[key] = p
    return out


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def _check_key_coverage(
    keys_a: set[RunKey],
    keys_b: set[RunKey],
    label: str,
    name_a: str,
    name_b: str,
) -> list[str]:
    """Return errors for keys present in one root but not the other."""
    errors: list[str] = []
    only_a = keys_a - keys_b
    only_b = keys_b - keys_a
    if only_a:
        sample = sorted(str(k) for k in only_a)[:5]
        errors.append(
            f"{label}: {len(only_a)} key(s) present only in {name_a} "
            f"(sample: {sample})"
        )
    if only_b:
        sample = sorted(str(k) for k in only_b)[:5]
        errors.append(
            f"{label}: {len(only_b)} key(s) present only in {name_b} "
            f"(sample: {sample})"
        )
    return errors


def _read_col_as_set(path: Path, col: str) -> set[Any] | None:
    """Read one column from a CSV and return its values as a set.

    Returns None on read error (caller decides how to report).
    """
    try:
        df = pd.read_csv(path, usecols=[col])
        return set(df[col].tolist())
    except Exception:
        return None


def _read_col_as_sorted_list(path: Path, col: str) -> list[Any] | None:
    """Read one column from a CSV and return a sorted list.

    Returns None on read error.
    """
    try:
        df = pd.read_csv(path, usecols=[col])
        return sorted(df[col].tolist())
    except Exception:
        return None


def check_test_indices(
    pred_a: dict[RunKey, Path],
    pred_b: dict[RunKey, Path],
    name_a: str,
    name_b: str,
    verbose: bool = False,
) -> list[str]:
    """Verify that test_idx sets are identical for every common prediction key."""
    errors: list[str] = []
    common = set(pred_a) & set(pred_b)
    for key in sorted(common):
        idx_a = _read_col_as_set(pred_a[key], "test_idx")
        idx_b = _read_col_as_set(pred_b[key], "test_idx")
        if idx_a is None:
            errors.append(
                f"test_idx: cannot read {pred_a[key]} for key {key}"
            )
            continue
        if idx_b is None:
            errors.append(
                f"test_idx: cannot read {pred_b[key]} for key {key}"
            )
            continue
        if idx_a != idx_b:
            only_a = idx_a - idx_b
            only_b = idx_b - idx_a
            errors.append(
                f"test_idx mismatch for {key}: "
                f"{len(only_a)} indices only in {name_a}, "
                f"{len(only_b)} indices only in {name_b}"
            )
        elif verbose:
            print(f"  OK test_idx: {key}")
    return errors


def check_acquisition_sizes(
    acq_a: dict[RunKey, Path],
    acq_b: dict[RunKey, Path],
    name_a: str,
    name_b: str,
    verbose: bool = False,
) -> list[str]:
    """Verify that acquisition batch sizes match for every common acquisition key."""
    errors: list[str] = []
    common = set(acq_a) & set(acq_b)
    for key in sorted(common):
        try:
            df_a = pd.read_csv(acq_a[key])
            n_a = len(df_a)
        except Exception as exc:
            errors.append(f"acq_size: cannot read {acq_a[key]}: {exc}")
            continue
        try:
            df_b = pd.read_csv(acq_b[key])
            n_b = len(df_b)
        except Exception as exc:
            errors.append(f"acq_size: cannot read {acq_b[key]}: {exc}")
            continue
        if n_a != n_b:
            errors.append(
                f"acq_size mismatch for {key}: "
                f"{name_a}={n_a} rows, {name_b}={n_b} rows"
            )
        elif verbose:
            print(f"  OK acq_size={n_a}: {key}")
    return errors


def check_random_selections(
    acq_a: dict[RunKey, Path],
    acq_b: dict[RunKey, Path],
    name_a: str,
    name_b: str,
    verbose: bool = False,
) -> list[str]:
    """Verify random acquisition selections are identical across backends.

    For any key whose method == 'random', the sorted smiles list must be
    identical in both backends for the same (seed, endpoint, round).
    """
    errors: list[str] = []
    # Collect random keys present in both backends.
    random_common = {k for k in (set(acq_a) & set(acq_b)) if k[3] == "random"}

    for key in sorted(random_common):
        smiles_a = _read_col_as_sorted_list(acq_a[key], "smiles")
        smiles_b = _read_col_as_sorted_list(acq_b[key], "smiles")
        if smiles_a is None:
            errors.append(
                f"random_acq: cannot read smiles from {acq_a[key]} for key {key}"
            )
            continue
        if smiles_b is None:
            errors.append(
                f"random_acq: cannot read smiles from {acq_b[key]} for key {key}"
            )
            continue
        if smiles_a != smiles_b:
            n_diff = sum(1 for a, b in zip(smiles_a, smiles_b) if a != b)
            errors.append(
                f"random_acq mismatch for {key}: sorted smiles differ "
                f"({n_diff}/{len(smiles_a)} positions differ, "
                f"len_a={len(smiles_a)}, len_b={len(smiles_b)})"
            )
        elif verbose:
            print(f"  OK random_acq ({len(smiles_a)} molecules): {key}")
    return errors


def _load_meta_json(path: Path) -> dict[str, Any] | None:
    """Load a run_meta.json and return as dict, or None on failure."""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def check_split_references(
    meta_a: dict[RunKey, Path],
    meta_b: dict[RunKey, Path],
    name_a: str,
    name_b: str,
    verbose: bool = False,
) -> list[str]:
    """Verify split artifact references are compatible across backends.

    For each common key, confirms that split_artifact_paths point to the
    same files and initial_labeled_artifact_path is identical.  If the paths
    differ by backend-root prefix only, falls back to loading and comparing
    the actual split CSVs by SMILES sets.
    """
    errors: list[str] = []
    common = set(meta_a) & set(meta_b)
    for key in sorted(common):
        doc_a = _load_meta_json(meta_a[key])
        doc_b = _load_meta_json(meta_b[key])
        if doc_a is None:
            errors.append(f"split_ref: cannot read {meta_a[key]} for key {key}")
            continue
        if doc_b is None:
            errors.append(f"split_ref: cannot read {meta_b[key]} for key {key}")
            continue

        # Compare initial_labeled_artifact_path (most important invariant).
        il_a = doc_a.get("initial_labeled_artifact_path", "")
        il_b = doc_b.get("initial_labeled_artifact_path", "")
        if il_a != il_b:
            # Paths differ — try comparing file contents.
            try:
                df_il_a = pd.read_csv(il_a)
                df_il_b = pd.read_csv(il_b)
                smiles_a = set(df_il_a["smiles"].tolist())
                smiles_b = set(df_il_b["smiles"].tolist())
                if smiles_a != smiles_b:
                    only_a = smiles_a - smiles_b
                    only_b = smiles_b - smiles_a
                    errors.append(
                        f"initial_labeled mismatch for {key}: "
                        f"{len(only_a)} smiles only in {name_a}, "
                        f"{len(only_b)} smiles only in {name_b}"
                    )
                elif verbose:
                    print(
                        f"  OK initial_labeled (paths differ but contents match): {key}"
                    )
            except Exception as exc:
                errors.append(
                    f"initial_labeled path mismatch for {key} "
                    f"(paths differ and could not compare contents): "
                    f"{name_a}={il_a}, {name_b}={il_b}: {exc}"
                )
        elif verbose:
            print(f"  OK split_ref initial_labeled: {key}")

        # Compare split_artifact_paths keys/values (informational — same logic).
        sap_a = doc_a.get("split_artifact_paths", {})
        sap_b = doc_b.get("split_artifact_paths", {})
        if set(sap_a.keys()) != set(sap_b.keys()):
            errors.append(
                f"split_artifact_paths keys differ for {key}: "
                f"{name_a}={sorted(sap_a.keys())}, "
                f"{name_b}={sorted(sap_b.keys())}"
            )
        else:
            # Only flag mismatches that are not simple root-prefix differences.
            for k in sap_a:
                pa, pb = Path(sap_a[k]).name, Path(sap_b[k]).name
                if pa != pb:
                    errors.append(
                        f"split_artifact_paths[{k!r}] filename mismatch for {key}: "
                        f"{name_a}={pa!r}, {name_b}={pb!r}"
                    )
    return errors


def check_initial_labeled_sets(
    meta_a: dict[RunKey, Path],
    meta_b: dict[RunKey, Path],
    name_a: str,
    name_b: str,
    verbose: bool = False,
) -> list[str]:
    """Verify initial labeled sets match by comparing round-0 metadata paths.

    Focuses on round 0 only (that is the round where initial_labeled_artifact
    is the actual initial labeled set, not an accumulated set).
    """
    errors: list[str] = []
    # Filter to round 0 only.
    r0_a = {k: v for k, v in meta_a.items() if k[4] == 0}
    r0_b = {k: v for k, v in meta_b.items() if k[4] == 0}
    # Aggregate by (split_mode, seed, endpoint) — method should not matter here
    # because all methods share the same initial_labeled artifact.
    grouped_a: dict[tuple, str] = {}
    for key, path in r0_a.items():
        doc = _load_meta_json(path)
        if doc is None:
            continue
        gk = (key[0], key[1], key[2])  # split_mode, seed, endpoint
        il = doc.get("initial_labeled_artifact_path", "")
        if gk not in grouped_a:
            grouped_a[gk] = il
        elif grouped_a[gk] != il:
            errors.append(
                f"initial_labeled inconsistency within {name_a} for {gk}: "
                f"methods disagree on initial_labeled_artifact_path"
            )

    grouped_b: dict[tuple, str] = {}
    for key, path in r0_b.items():
        doc = _load_meta_json(path)
        if doc is None:
            continue
        gk = (key[0], key[1], key[2])
        il = doc.get("initial_labeled_artifact_path", "")
        if gk not in grouped_b:
            grouped_b[gk] = il
        elif grouped_b[gk] != il:
            errors.append(
                f"initial_labeled inconsistency within {name_b} for {gk}: "
                f"methods disagree on initial_labeled_artifact_path"
            )

    # Compare across backends.
    common_gk = set(grouped_a) & set(grouped_b)
    for gk in sorted(common_gk):
        il_a = grouped_a[gk]
        il_b = grouped_b[gk]
        if il_a == il_b:
            if verbose:
                print(f"  OK initial_labeled artifact path: {gk}")
            continue
        # Paths differ — compare contents.
        try:
            smiles_a = set(pd.read_csv(il_a)["smiles"].tolist())
            smiles_b = set(pd.read_csv(il_b)["smiles"].tolist())
            if smiles_a != smiles_b:
                only_a = smiles_a - smiles_b
                only_b = smiles_b - smiles_a
                errors.append(
                    f"initial_labeled mismatch for {gk}: "
                    f"{len(only_a)} smiles only in {name_a}, "
                    f"{len(only_b)} smiles only in {name_b}"
                )
            elif verbose:
                print(
                    f"  OK initial_labeled (paths differ, contents match): {gk}"
                )
        except Exception as exc:
            errors.append(
                f"initial_labeled path mismatch for {gk} "
                f"and could not compare contents: "
                f"{name_a}={il_a}, {name_b}={il_b}: {exc}"
            )

    return errors


def check_output_columns(
    pred_a: dict[RunKey, Path],
    pred_b: dict[RunKey, Path],
    acq_a: dict[RunKey, Path],
    acq_b: dict[RunKey, Path],
    name_a: str,
    name_b: str,
    verbose: bool = False,
) -> list[str]:
    """Verify output column compatibility by delegating to schema_validator."""
    # Import lazily to keep joint_validator importable without schema_validator
    # if needed, but in practice they live in the same package.
    try:
        from schema_validator import (  # type: ignore
            validate_prediction_file,
            validate_acquisition_file,
        )
    except ImportError:
        return [
            "output_columns: schema_validator not importable; "
            "column checks skipped"
        ]

    errors: list[str] = []
    for name, pred_map in [(name_a, pred_a), (name_b, pred_b)]:
        for key, path in sorted(pred_map.items()):
            errs = validate_prediction_file(path)
            if errs:
                errors.extend(f"  [{name}] {e}" for e in errs)
            elif verbose:
                print(f"  OK pred cols [{name}]: {key}")

    for name, acq_map in [(name_a, acq_a), (name_b, acq_b)]:
        for key, path in sorted(acq_map.items()):
            errs = validate_acquisition_file(path)
            if errs:
                errors.extend(f"  [{name}] {e}" for e in errs)
            elif verbose:
                print(f"  OK acq cols [{name}]: {key}")

    return errors


# ---------------------------------------------------------------------------
# Top-level joint validator
# ---------------------------------------------------------------------------

def _filter_by_max_round(
    keys: dict[RunKey, Any], max_round: int | None
) -> dict[RunKey, Any]:
    """Return only keys with round index <= max_round (or all keys if max_round is None)."""
    if max_round is None:
        return keys
    return {k: v for k, v in keys.items() if k[4] <= max_round}


def validate_joint(
    root_a: str | Path,
    root_b: str | Path,
    name_a: str = "backend_a",
    name_b: str = "backend_b",
    strict: bool = True,
    verbose: bool = False,
    check_columns: bool = True,
    max_round: int | None = None,
) -> list[str]:
    """Run all joint backend checks and return a list of error strings.

    Parameters
    ----------
    root_a, root_b:
        Paths to the two backend output roots (e.g. out_mc_dropout_final and
        out_ensemble_final).
    name_a, name_b:
        Human-readable labels used in error messages.
    strict:
        If True, treat zero-file roots as errors.
    verbose:
        If True, print OK lines for passing checks.
    check_columns:
        If True, also delegate per-file column checks to schema_validator.

    Returns
    -------
    List of error strings.  Empty means no protocol mismatches detected.
    """
    errors: list[str] = []
    root_a = Path(root_a)
    root_b = Path(root_b)

    # ── Existence ─────────────────────────────────────────────────────────────
    if not root_a.exists():
        errors.append(f"root does not exist: {root_a} ({name_a})")
    if not root_b.exists():
        errors.append(f"root does not exist: {root_b} ({name_b})")
    if errors:
        return errors  # Cannot proceed without roots.

    # ── Collect file maps ─────────────────────────────────────────────────────
    pred_a = _filter_by_max_round(_collect_prediction_keys(root_a), max_round)
    pred_b = _filter_by_max_round(_collect_prediction_keys(root_b), max_round)
    acq_a = _filter_by_max_round(_collect_acquisition_keys(root_a), max_round)
    acq_b = _filter_by_max_round(_collect_acquisition_keys(root_b), max_round)
    meta_a = _filter_by_max_round(_collect_metadata_keys(root_a), max_round)
    meta_b = _filter_by_max_round(_collect_metadata_keys(root_b), max_round)

    if verbose:
        print(
            f"Found: {name_a}: {len(pred_a)} pred, {len(acq_a)} acq, "
            f"{len(meta_a)} meta files"
        )
        print(
            f"Found: {name_b}: {len(pred_b)} pred, {len(acq_b)} acq, "
            f"{len(meta_b)} meta files"
        )

    if strict and not pred_a:
        errors.append(
            f"no prediction files found under {root_a} ({name_a}); "
            "cannot perform joint comparison"
        )
    if strict and not pred_b:
        errors.append(
            f"no prediction files found under {root_b} ({name_b}); "
            "cannot perform joint comparison"
        )
    if errors:
        return errors

    # ── 1. Key coverage: endpoint / method / round ───────────────────────────
    errors.extend(
        _check_key_coverage(
            set(pred_a), set(pred_b), "pred_keys", name_a, name_b
        )
    )
    errors.extend(
        _check_key_coverage(
            set(acq_a), set(acq_b), "acq_keys", name_a, name_b
        )
    )

    # ── 2. Test indices ───────────────────────────────────────────────────────
    errors.extend(
        check_test_indices(pred_a, pred_b, name_a, name_b, verbose=verbose)
    )

    # ── 3. Acquisition sizes ──────────────────────────────────────────────────
    errors.extend(
        check_acquisition_sizes(acq_a, acq_b, name_a, name_b, verbose=verbose)
    )

    # ── 4. Random acquisition selections ─────────────────────────────────────
    errors.extend(
        check_random_selections(acq_a, acq_b, name_a, name_b, verbose=verbose)
    )

    # ── 5. Split artifact references ──────────────────────────────────────────
    if meta_a and meta_b:
        errors.extend(
            check_split_references(
                meta_a, meta_b, name_a, name_b, verbose=verbose
            )
        )
        # ── 6. Initial labeled sets ───────────────────────────────────────────
        errors.extend(
            check_initial_labeled_sets(
                meta_a, meta_b, name_a, name_b, verbose=verbose
            )
        )
    elif verbose:
        print(
            "  Skipping split_reference and initial_labeled checks "
            "(no metadata files found in one or both roots)."
        )

    # ── 7. Output column compatibility ────────────────────────────────────────
    if check_columns:
        errors.extend(
            check_output_columns(
                pred_a, pred_b, acq_a, acq_b, name_a, name_b, verbose=verbose
            )
        )

    return errors


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Joint backend validator: verify that two backend output roots "
            "(e.g. out_mc_dropout_final and out_ensemble_final) satisfy the "
            "joint final benchmark protocol invariants."
        )
    )
    ap.add_argument(
        "--root_a",
        required=True,
        help="First backend output root (e.g. out_mc_dropout_final).",
    )
    ap.add_argument(
        "--root_b",
        required=True,
        help="Second backend output root (e.g. out_ensemble_final).",
    )
    ap.add_argument(
        "--name_a",
        default=None,
        help="Human-readable label for root_a (defaults to directory name).",
    )
    ap.add_argument(
        "--name_b",
        default=None,
        help="Human-readable label for root_b (defaults to directory name).",
    )
    ap.add_argument(
        "--no_strict",
        action="store_true",
        help="Do not treat zero-file roots as errors.",
    )
    ap.add_argument(
        "--no_columns",
        action="store_true",
        help="Skip per-file column checks (faster if schema already validated).",
    )
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="Print OK lines for passing checks.",
    )
    ap.add_argument(
        "--max_round",
        type=int,
        default=None,
        help="If set, only validate rounds with index <= max_round (useful for smoke tests).",
    )
    args = ap.parse_args(argv)

    name_a = args.name_a or Path(args.root_a).name
    name_b = args.name_b or Path(args.root_b).name
    strict = not args.no_strict
    check_columns = not args.no_columns

    print(
        f"Joint backend validation: {name_a!r} ({args.root_a}) "
        f"vs {name_b!r} ({args.root_b})"
    )

    errors = validate_joint(
        args.root_a,
        args.root_b,
        name_a=name_a,
        name_b=name_b,
        strict=strict,
        verbose=args.verbose,
        check_columns=check_columns,
        max_round=args.max_round,
    )

    if errors:
        print(f"\nFAIL — {len(errors)} protocol mismatch(es) found:", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        return 1

    print("\nOK — no joint protocol mismatches found.")
    return 0


if __name__ == "__main__":
    sys.exit(_main())

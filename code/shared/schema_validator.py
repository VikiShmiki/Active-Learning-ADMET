#!/usr/bin/env python3
"""Lightweight prediction/acquisition schema validator for the Deep Ensemble.

Validates that output CSVs produced by run_active_learning.py contain all
required columns and key fields defined in AGENTS.md.  Can also confirm that
two backend output roots do not overlap (no backend overwrites the other).

Usage (CLI):
    # Validate one backend root
    python code/shared/schema_validator.py --out_root /tmp/admet_de_smoke

    # Validate two backend roots and check for overlap
    python code/shared/schema_validator.py \\
        --out_root_a out_mc_dropout_final \\
        --out_root_b out_ensemble_final \\
        --check_no_overlap

Importable API:
    from schema_validator import validate_out_root, check_no_overlap
    issues = validate_out_root("/tmp/admet_de_smoke", strict=True)
    overlap = check_no_overlap("out_mc_dropout_final", "out_ensemble_final")
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Required column lists (from AGENTS.md)
# ---------------------------------------------------------------------------

REQUIRED_PREDICTION_COLS: list[str] = [
    "seed", "endpoint", "backend", "method", "round", "labeled",
    "test_idx", "smiles",
    "y_true", "y_true_t", "pred_mean_t", "y_pred",
    "lower_t", "upper_t", "lower", "upper",
    "aleatoric_var", "epistemic_var", "total_var", "interval_var_t",
    "mutual_info", "covered", "abs_error", "sq_error",
    "calibration_mode",
    "uncertainty_backend", "ensemble_size", "member_seeds",
    "mc_passes_acq", "mc_passes_eval",
]

REQUIRED_ACQUISITION_COLS: list[str] = [
    "seed", "endpoint", "method", "backend", "round",
    "selection_rank", "pool_idx", "smiles", "true_label",
    "epistemic_var", "aleatoric_var", "total_var", "mutual_info",
    "ensemble_size", "member_seeds", "mc_passes_acq", "mc_passes_eval",
]

# Columns that uniquely identify a prediction row for pairing.
PREDICTION_KEY_COLS: list[str] = ["seed", "endpoint", "method", "round", "test_idx"]

# Backend-specific metadata columns required in prediction files.
BACKEND_METADATA_COLS: list[str] = [
    "uncertainty_backend", "ensemble_size", "member_seeds",
    "mc_passes_acq", "mc_passes_eval",
]


# ---------------------------------------------------------------------------
# Per-file validators
# ---------------------------------------------------------------------------

def _check_csv_columns(
    path: str | Path,
    required: list[str],
    label: str,
) -> list[str]:
    """Return list of error strings for a single CSV file."""
    path = Path(path)
    errors: list[str] = []
    try:
        df = pd.read_csv(path, nrows=0)  # headers only — fast
    except Exception as exc:
        return [f"{label}: cannot read CSV {path}: {exc}"]

    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append(
            f"{label}: {path.name}: missing columns: {missing}"
        )
    return errors


def validate_prediction_file(path: str | Path) -> list[str]:
    """Validate a single prediction CSV against the required schema."""
    return _check_csv_columns(path, REQUIRED_PREDICTION_COLS, "prediction")


def validate_acquisition_file(path: str | Path) -> list[str]:
    """Validate a single acquisition CSV against the required schema."""
    return _check_csv_columns(path, REQUIRED_ACQUISITION_COLS, "acquisition")


# ---------------------------------------------------------------------------
# Directory-level scanner
# ---------------------------------------------------------------------------

def _find_files(root: str | Path, pattern: str) -> list[Path]:
    """Recursively find files matching a glob pattern under root."""
    return sorted(Path(root).rglob(pattern))


def validate_out_root(
    out_root: str | Path,
    strict: bool = True,
    verbose: bool = False,
) -> list[str]:
    """Scan an output root and validate all prediction and acquisition CSVs.

    Parameters
    ----------
    out_root:
        Root directory produced by run_active_learning.py.
    strict:
        If True, treat zero prediction files as an error.
    verbose:
        If True, print per-file results to stdout.

    Returns
    -------
    List of error strings (empty means no issues found).
    """
    out_root = Path(out_root)
    all_errors: list[str] = []

    if not out_root.exists():
        return [f"output root does not exist: {out_root}"]

    # ── Prediction files ─────────────────────────────────────────────────────
    pred_files = _find_files(out_root, "*_test_predictions.csv")
    if not pred_files and strict:
        all_errors.append(
            f"no prediction CSVs found under {out_root} "
            "(expected files matching *_test_predictions.csv)"
        )

    for fp in pred_files:
        errs = validate_prediction_file(fp)
        if errs:
            all_errors.extend(errs)
        elif verbose:
            print(f"  OK pred: {fp.relative_to(out_root)}")

    # ── Acquisition files ────────────────────────────────────────────────────
    acq_files_selected = _find_files(out_root, "round*_selected.csv")
    acq_files_initial = _find_files(out_root, "round*_initial_labeled.csv")
    acq_files = acq_files_selected + acq_files_initial

    if not acq_files and strict:
        all_errors.append(
            f"no acquisition CSVs found under {out_root} "
            "(expected files matching round*_selected.csv)"
        )

    for fa in acq_files_selected:
        errs = validate_acquisition_file(fa)
        if errs:
            all_errors.extend(errs)
        elif verbose:
            print(f"  OK acq : {fa.relative_to(out_root)}")

    # ── Backend metadata spot-check on first prediction file ─────────────────
    if pred_files:
        fp = pred_files[0]
        try:
            df_head = pd.read_csv(fp, nrows=1)
            missing_meta = [
                c for c in BACKEND_METADATA_COLS if c not in df_head.columns
            ]
            if missing_meta:
                all_errors.append(
                    f"backend metadata columns missing in {fp.name}: {missing_meta}"
                )
        except Exception as exc:
            all_errors.append(f"cannot read first prediction file {fp}: {exc}")

    if verbose:
        print(
            f"Scanned {len(pred_files)} prediction file(s) and "
            f"{len(acq_files_selected)} acquisition file(s) under {out_root}."
        )

    return all_errors


# ---------------------------------------------------------------------------
# Overlap check — confirms two backend roots do not share any output paths
# ---------------------------------------------------------------------------

def check_no_overlap(
    root_a: str | Path,
    root_b: str | Path,
) -> list[str]:
    """Return errors if any output file paths overlap between two roots.

    Both roots are resolved to absolute paths.  A non-existent root is not
    an error here (the root may not have been generated yet).
    """
    a = Path(root_a).resolve()
    b = Path(root_b).resolve()
    errors: list[str] = []

    # Direct containment check.
    try:
        b.relative_to(a)
        errors.append(
            f"root_b ({b}) is a subdirectory of root_a ({a}) — "
            "backends would share an output directory."
        )
    except ValueError:
        pass
    try:
        a.relative_to(b)
        errors.append(
            f"root_a ({a}) is a subdirectory of root_b ({b}) — "
            "backends would share an output directory."
        )
    except ValueError:
        pass

    if errors:
        return errors

    # Check for actual overlapping files if both roots exist.
    if a.exists() and b.exists():
        files_a = {f.relative_to(a) for f in a.rglob("*") if f.is_file()}
        files_b = {f.relative_to(b) for f in b.rglob("*") if f.is_file()}
        shared = files_a & files_b
        if shared:
            sample = sorted(str(p) for p in shared)[:5]
            errors.append(
                f"{len(shared)} file(s) exist at identical relative paths "
                f"in both roots (sample: {sample}); backends may be writing "
                "to the same location."
            )

    return errors


# ---------------------------------------------------------------------------
# Summary helper
# ---------------------------------------------------------------------------

def summarise_out_root(out_root: str | Path) -> dict[str, Any]:
    """Return a dict describing what was found under out_root."""
    out_root = Path(out_root)
    pred_files = _find_files(out_root, "*_test_predictions.csv")
    acq_files = _find_files(out_root, "round*_selected.csv")
    meta_files = _find_files(out_root, "*_run_meta.json")

    return {
        "out_root": str(out_root),
        "exists": out_root.exists(),
        "prediction_files": len(pred_files),
        "acquisition_files": len(acq_files),
        "metadata_files": len(meta_files),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Validate Deep Ensemble (or MC-Dropout) output schema."
    )
    ap.add_argument(
        "--out_root",
        default=None,
        help="Single backend output root to validate.",
    )
    ap.add_argument(
        "--out_root_a",
        default=None,
        help="First backend root (for overlap check).",
    )
    ap.add_argument(
        "--out_root_b",
        default=None,
        help="Second backend root (for overlap check).",
    )
    ap.add_argument(
        "--check_no_overlap",
        action="store_true",
        help="Verify that --out_root_a and --out_root_b do not share paths.",
    )
    ap.add_argument(
        "--no_strict",
        action="store_true",
        help="Do not treat zero-file roots as errors (useful for empty smoke dirs).",
    )
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-file OK/FAIL lines.",
    )
    args = ap.parse_args(argv)

    strict = not args.no_strict
    all_errors: list[str] = []

    if args.out_root:
        print(f"Validating {args.out_root} …")
        summary = summarise_out_root(args.out_root)
        print(
            f"  found: {summary['prediction_files']} pred, "
            f"{summary['acquisition_files']} acq, "
            f"{summary['metadata_files']} meta files"
        )
        errs = validate_out_root(args.out_root, strict=strict, verbose=args.verbose)
        all_errors.extend(errs)

    if args.out_root_a and args.out_root_b:
        print(f"Validating {args.out_root_a} …")
        errs_a = validate_out_root(
            args.out_root_a, strict=strict, verbose=args.verbose
        )
        all_errors.extend(errs_a)

        print(f"Validating {args.out_root_b} …")
        errs_b = validate_out_root(
            args.out_root_b, strict=strict, verbose=args.verbose
        )
        all_errors.extend(errs_b)

    if args.check_no_overlap:
        if not (args.out_root_a and args.out_root_b):
            print(
                "ERROR: --check_no_overlap requires both --out_root_a and --out_root_b.",
                file=sys.stderr,
            )
            return 1
        print(
            f"Checking no overlap between {args.out_root_a} and {args.out_root_b} …"
        )
        overlap_errs = check_no_overlap(args.out_root_a, args.out_root_b)
        all_errors.extend(overlap_errs)

    if all_errors:
        print(f"\nFAIL — {len(all_errors)} issue(s) found:", file=sys.stderr)
        for e in all_errors:
            print(f"  {e}", file=sys.stderr)
        return 1

    print("\nOK — no schema issues found.")
    return 0


if __name__ == "__main__":
    sys.exit(_main())

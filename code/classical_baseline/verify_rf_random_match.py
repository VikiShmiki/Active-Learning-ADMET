#!/usr/bin/env python3
"""Verify that the RF backend's random arm matches the locked GNN random arms.

The RF active-learning backend claims a three-way matched random baseline: for
a given seed, endpoint and round it must select exactly the same molecules as
``out_mc_dropout_paper_ready`` and ``out_ensemble_paper_ready``, because all
three draw from the same ``pool_order``-sorted pool with the same RNG formula
(``default_rng(seed * 100000 + 17 + 9000)``, one ``permutation`` per round).

This script checks the claim two ways:

``simulate`` (default)
    Replays the RNG against the locked split artifacts, without training
    anything. Cheap, and worth running before committing any compute.

``compare``
    Compares acquisition CSVs actually written by the RF run against the
    locked GNN CSVs, including selection order.

Exit status is non-zero if any mismatch is found.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE_ROOT = os.path.dirname(_HERE)
for _sub in ("shared",):
    _path = os.path.join(_CODE_ROOT, _sub)
    if _path not in sys.path:
        sys.path.insert(0, _path)

from shared_splits import load_split_artifacts  # noqa: E402

PAPER_ENDPOINTS = [
    "LogD", "KSOL", "HLM CLint", "MLM CLint", "Caco-2 Papp A->B",
    "Caco-2 Permeability Efflux", "MPPB", "MBPB",
]


def locked_random_rounds(root: str, split_mode: str, seed: int, endpoint: str) -> dict[int, pd.DataFrame]:
    acq_dir = os.path.join(root, "outputs_acquisition", split_mode, f"seed{seed}", endpoint, "random")
    out: dict[int, pd.DataFrame] = {}
    if not os.path.isdir(acq_dir):
        return out
    for name in sorted(os.listdir(acq_dir)):
        if not (name.startswith("round") and name.endswith("_selected.csv")):
            continue
        try:
            r = int(name[len("round"):].split("_", 1)[0])
        except ValueError:
            continue
        out[r] = pd.read_csv(os.path.join(acq_dir, name))
    return out


def simulate(split_root: str, split_mode: str, seed: int, endpoint: str,
             acq_size: int, max_rounds: int) -> dict[int, list[str]]:
    """Replay the protocol RNG to get the random selection per round."""
    artifacts = load_split_artifacts(split_root, split_mode, seed, endpoint)
    pool = list(artifacts["pool"]["smiles"].values)
    rng = np.random.default_rng(int(seed) * 100000 + 17 + 9000)
    out: dict[int, list[str]] = {}
    r = 0
    while pool and r < max_rounds:
        r += 1
        k = min(acq_size, len(pool))
        idx = rng.permutation(len(pool))[:k].tolist()
        chosen = [pool[i] for i in idx]
        out[r] = chosen
        chosen_set = set(chosen)
        pool = [s for s in pool if s not in chosen_set]
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default="simulate", choices=["simulate", "compare"])
    p.add_argument("--split_root", default="outputs_splits_final")
    p.add_argument("--split_mode", default="cluster")
    p.add_argument("--reference_roots", default="out_mc_dropout_paper_ready,out_ensemble_paper_ready")
    p.add_argument("--rf_root", default="out_rf_al")
    p.add_argument("--endpoints", default=",".join(PAPER_ENDPOINTS))
    p.add_argument("--seeds", default=",".join(map(str, range(10))))
    p.add_argument("--acq_size", type=int, default=48)
    p.add_argument("--max_rounds", type=int, default=10)
    p.add_argument("--ordered", action="store_true",
                   help="Also require identical selection order, not just the same set.")
    args = p.parse_args()

    endpoints = [x.strip() for x in args.endpoints.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    ref_roots = [x.strip() for x in args.reference_roots.split(",") if x.strip()]

    checked = 0
    mismatches: list[str] = []
    skipped: list[str] = []

    for endpoint in endpoints:
        for seed in seeds:
            if args.mode == "simulate":
                try:
                    produced = {r: v for r, v in simulate(
                        args.split_root, args.split_mode, seed, endpoint,
                        args.acq_size, args.max_rounds,
                    ).items()}
                except FileNotFoundError as exc:
                    skipped.append(f"{endpoint}/seed{seed}: {exc}")
                    continue
            else:
                rf_rounds = locked_random_rounds(args.rf_root, args.split_mode, seed, endpoint)
                if not rf_rounds:
                    skipped.append(f"{endpoint}/seed{seed}: no RF random artifacts")
                    continue
                produced = {r: list(df["smiles"].astype(str).values) for r, df in rf_rounds.items()}

            for root in ref_roots:
                ref_rounds = locked_random_rounds(root, args.split_mode, seed, endpoint)
                if not ref_rounds:
                    skipped.append(f"{endpoint}/seed{seed}: no reference in {root}")
                    continue
                for r, ref_df in sorted(ref_rounds.items()):
                    if r not in produced:
                        skipped.append(f"{endpoint}/seed{seed}/round{r}: absent on RF side")
                        continue
                    ref_smiles = list(ref_df["smiles"].astype(str).values)
                    got = [str(s) for s in produced[r]]
                    checked += 1
                    if args.ordered:
                        ok = got == ref_smiles
                        kind = "order"
                    else:
                        ok = set(got) == set(ref_smiles) and len(got) == len(ref_smiles)
                        kind = "set"
                    if not ok:
                        overlap = len(set(got) & set(ref_smiles))
                        mismatches.append(
                            f"{root} {endpoint}/seed{seed}/round{r}: {kind} mismatch "
                            f"(n_ref={len(ref_smiles)}, n_got={len(got)}, overlap={overlap})"
                        )

    print(f"[verify] mode={args.mode} comparisons={checked} mismatches={len(mismatches)}")
    for line in skipped[:20]:
        print(f"  [skip] {line}")
    if len(skipped) > 20:
        print(f"  [skip] ... and {len(skipped) - 20} more")
    for line in mismatches[:40]:
        print(f"  [FAIL] {line}")
    if len(mismatches) > 40:
        print(f"  [FAIL] ... and {len(mismatches) - 40} more")

    if checked == 0:
        print("[verify] NOTHING CHECKED — paths are probably wrong.")
        return 2
    if mismatches:
        print("[verify] RESULT: mismatch — the random arm is NOT matched.")
        return 1
    print("[verify] RESULT: all random selections match the locked GNN runs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

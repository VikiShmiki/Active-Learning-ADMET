#!/usr/bin/env python3
"""Validate every paired backend cell before similarity-study analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from joint_validator import validate_joint
from schema_validator import validate_out_root
from shared_splits import parse_seeds, resolve_endpoint_specs
from similarity_analysis import METHODS, MODES, SLUGS, prediction_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_root", default="out_similarity")
    parser.add_argument("--endpoints", default="KSOL,HLM CLint,Caco-2 Permeability Efflux")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--max_round", type=int, default=10)
    args = parser.parse_args()
    root = Path(args.run_root)
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    if not modes or any(x not in MODES for x in modes):
        parser.error("invalid --modes")
    if not methods or any(x not in METHODS for x in methods):
        parser.error("invalid --methods")
    errors = []
    count = 0
    for mode in modes:
        for spec in resolve_endpoint_specs(args.endpoints):
            endpoint = spec.label
            for seed in parse_seeds(args.seeds):
                mc = root / mode / "mc_dropout" / f"seed{seed}" / SLUGS[endpoint]
                de = root / mode / "deep_ensemble" / f"seed{seed}" / SLUGS[endpoint]
                for backend, cell_root in (("mc_dropout", mc), ("deep_ensemble", de)):
                    errors.extend(validate_out_root(cell_root))
                    for method in methods:
                        for round_idx in range(args.max_round + 1):
                            pred = prediction_path(root, mode, backend, seed, endpoint, method, round_idx)
                            meta = (cell_root / "metadata" / mode / f"seed{seed}" /
                                    endpoint / method / f"round{round_idx}_run_meta.json")
                            if not pred.is_file():
                                errors.append(f"missing prediction: {pred}")
                            if not meta.is_file():
                                errors.append(f"missing metadata: {meta}")
                            else:
                                record = json.loads(meta.read_text())
                                if record.get("transform_fit_scope") != "initial_labeled":
                                    errors.append(f"transform not fitted on initial labels: {meta}")
                errors.extend(validate_joint(mc, de, "mc_dropout", "deep_ensemble",
                                             max_round=args.max_round))
                count += 1
                print(f"[validated] {mode} {endpoint} seed={seed}", flush=True)
    if errors:
        for error in errors[:50]:
            print(f"ERROR: {error}")
        raise SystemExit(f"{len(errors)} validation error(s) across {count} cells")
    print(f"[done] {count} paired cells validated")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Plot the released RF acquisition curves and between-seed variability."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ENDPOINTS = {
    "LogD": "LogD",
    "KSOL": "KSOL",
    "HLM CLint": "HLM CLint",
    "MLM CLint": "MLM CLint",
    "Caco-2 Papp A->B": "Caco-2 Papp A→B",
    "Caco-2 Permeability Efflux": "Caco-2 Efflux",
    "MPPB": "MPPB",
    "MBPB": "MBPB",
}
POLICIES = {
    "random": ("Random", "#222222", "-"),
    "epistemic": ("Epistemic", "#0072b2", "-"),
    "noiseaware": ("Noise-aware", "#cc79a7", "--"),
    "covdrop": ("COVDROP-style", "#009e73", "-."),
    "batchbald": ("NN-Cov", "#e69f00", ":"),
    "badge": ("BADGE-style", "#d55e00", "--"),
    "coreset": ("Core-set", "#56b4e9", "-"),
    "coreset_weighted": ("Weighted Core-set", "#7e57a4", "-."),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("analysis/rf_active_learning/learning_curves.csv"))
    parser.add_argument("--out", type=Path,
                        default=Path("supplementary/figures/rf_learning_curves.pdf"))
    args = parser.parse_args()

    curves = pd.read_csv(args.input).query("backend == 'random_forest'")
    fig, axes = plt.subplots(4, 2, figsize=(8.7, 9.6), sharex=True)
    for ax, (endpoint, title) in zip(axes.flat, ENDPOINTS.items()):
        endpoint_rows = curves.loc[curves.endpoint == endpoint]
        for method, (label, color, style) in POLICIES.items():
            rows = endpoint_rows.loc[endpoint_rows.method == method].sort_values("round")
            if rows.empty:
                raise ValueError(f"Missing RF curve for {endpoint}/{method}")
            rounds = rows["round"].to_numpy()
            mean = rows["RMSE_mean"].to_numpy()
            spread = rows["RMSE_std"].to_numpy()
            ax.fill_between(rounds, mean - spread, mean + spread, alpha=0.075,
                            color=color, linewidth=0)
            ax.plot(rounds, mean, label=label, color=color, linestyle=style,
                    linewidth=1.6 if method == "random" else 1.15)
        ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
        ax.set_ylabel("Test RMSE", fontsize=9)
        ax.set_xticks(range(0, 11, 2))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e0e0e0", linewidth=0.45)
        ax.set_axisbelow(True)
    for ax in axes[-1]:
        ax.set_xlabel("Acquisition round")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

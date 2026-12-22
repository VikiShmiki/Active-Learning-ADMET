#!/usr/bin/env python3
"""Plot the eight manuscript targets from the locked seed-0 training pools."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer

from final_protocol import DEFAULT_SPLIT_MODE, ENDPOINT_SPECS, FINAL_SPLIT_ROOT

SEED = 0
DISPLAY = {
    "LogD": ("LogD", "LogD (unitless)"),
    "KSOL": ("KSOL", r"Solubility ($\mu$M)"),
    "Caco-2 Papp A->B": (r"Caco-2 Papp A$\to$B", r"Permeability ($10^{-6}$ cm/s)"),
    "HLM CLint": ("HLM CLint", "Clearance (mL/min/kg)"),
    "MLM CLint": ("MLM CLint", "Clearance (mL/min/kg)"),
    "MPPB": ("MPPB", "Unbound fraction (%)"),
    "MBPB": ("MBPB", "Unbound fraction (%)"),
    "Caco-2 Permeability Efflux": ("Caco-2 Efflux Ratio", "Efflux ratio (unitless)"),
}


def histogram(ax, samples, title, x_label, color):
    counts, _, _ = ax.hist(samples, bins=35, color=color, edgecolor="white", linewidth=0.23)
    if counts.sum() != len(samples):
        raise ValueError(f"Histogram omitted observations: {title}")
    ax.set(title=title, xlabel=x_label)
    ax.spines[["right", "top"]].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    ax.tick_params(length=3, pad=2)


def main():
    root = Path(__file__).resolve().parents[2]
    split = root / FINAL_SPLIT_ROOT / DEFAULT_SPLIT_MODE / f"seed{SEED}"
    specs = {spec.label: spec for spec in ENDPOINT_SPECS}
    identity = [label for label in DISPLAY if specs[label].target_transform == "identity"]
    power = [label for label in DISPLAY if specs[label].target_transform != "identity"]
    samples = {}
    for label in DISPLAY:
        y = pd.read_csv(split / label / "train_pool.csv").y_true.to_numpy(float)
        if not len(y) or not np.isfinite(y).all():
            raise ValueError(f"Invalid training-pool labels: {label}")
        samples[label] = y

    with plt.rc_context({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(7.0, 7.7), layout="constrained")
        grid = fig.add_gridspec(2, 1, height_ratios=(1, len(power)))
        identity_grid = grid[0].subgridspec(1, len(identity))
        power_grid = grid[1].subgridspec(len(power), 2)
        fig.supylabel("Molecules", fontsize=9)

        for col, label in enumerate(identity):
            name, unit = DISPLAY[label]
            y = samples[label]
            ax = fig.add_subplot(identity_grid[0, col])
            histogram(ax, y, f"{name}\nIdentity transform", unit, "#2c6baa")
            print(f"{label}: {len(y)} molecules, identity")

        for row, label in enumerate(power):
            name, unit = DISPLAY[label]
            y = samples[label]
            if specs[label].target_transform == "boxcox_shift_or_identity_fallback":
                method, transform = "box-cox", "Box–Cox"
                values = y + (1e-6 - y.min() if y.min() <= 0.0 else 0.0)
            else:
                method, transform = "yeo-johnson", "Yeo–Johnson"
                values = y
            fit = PowerTransformer(method=method, standardize=True)
            z = fit.fit_transform(values.reshape(-1, 1)).ravel()
            exponent = fit.lambdas_[0]
            left = fig.add_subplot(power_grid[row, 0])
            right = fig.add_subplot(power_grid[row, 1])
            histogram(left, y, f"{name} (raw)", unit, "#2c6baa")
            histogram(right, z, rf"{transform} ($\lambda={exponent:.3f}$)",
                      "Standardized target", "#208174")
            print(f"{label}: {len(y)} molecules, {transform} lambda={exponent:.3f}")

        out = root / "supplementary" / "figures" / "target_transform_distributions.pdf"
        fig.savefig(out, metadata={"Title": "Training-pool target distributions, seed 0",
                                   "CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()

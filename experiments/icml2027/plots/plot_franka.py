"""Plot the stored paired summaries, without loading trajectories or models."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, help="Root of the December 12 reports")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    control = json.loads((args.reports / "confirm/paired.json").read_text())
    summaries = json.loads((args.reports / "next/aggregate.json").read_text())
    seeds = ("211", "212", "213")
    ink, muted, teal, orange = "#122942", "#567286", "#00746E", "#B84C1D"
    mpl.rcParams.update(
        {
            "font.size": 8.5,
            "text.color": ink,
            "pdf.fonttype": 42,
            "axes.labelcolor": ink,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 1.71), width_ratios=[1.1, 1, 1])
    fig.subplots_adjust(left=0.138, right=0.98, top=0.69, bottom=0.20, wspace=0.46)
    labels = [
        ("Execution success", "FM, seed 211"),
        ("Execution difference", "H² minus H¹, percentage points"),
        ("Path spread difference", "H² minus H¹, mm"),
    ]
    for index, ax in enumerate(axes):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=3, colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DCE4EA", linewidth=0.6)
        ax.set_ylim(-0.5, 2.5)
        offset = -0.56 if index == 0 else -0.20
        ax.text(
            offset,
            1.35,
            labels[index][0],
            transform=ax.transAxes,
            fontsize=9.5,
            weight="bold",
        )
        ax.text(
            offset,
            1.11,
            labels[index][1],
            transform=ax.transAxes,
            fontsize=8,
            color=muted,
        )
    first = axes[0]
    names = ("fm_euclid_seed211", "matched", "fm_h2_seed211")
    rates = np.array([control[name][0] * 100 for name in names])
    first.barh([2, 1, 0], rates, height=0.60, color=[muted, orange, teal])
    first.set_yticks([2, 1, 0], ["Euclidean", "Velocity H¹", "Acceleration H²"])
    first.set_xlim(0, 106)
    first.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
    for y, value in zip([2, 1, 0], rates):
        first.text(
            value + 2 if y == 2 else value - 3,
            y,
            f"{value:.1f}%",
            color=ink if y == 2 else "white",
            weight="bold",
            va="center",
            ha="left" if y == 2 else "right",
            fontsize=8,
        )
    for ax, metric, limits, ticks in (
        (axes[1], "difference", (-4.6, 3.1), [-4, -2, 0, 2]),
        (axes[2], "delta", (-0.45, 15.7), [0, 5, 10, 15]),
    ):
        ax.axvline(0, color=muted, linestyle="--", linewidth=0.8)
        ax.set_yticks([2, 1, 0], seeds)
        ax.set_xlim(limits)
        ax.set_xticks(ticks)
        for seed, y in zip(seeds, [2, 1, 0]):
            values = np.asarray(summaries[seed][metric])
            center, lo, hi = values[0] if metric == "delta" else 100 * values
            ax.errorbar(
                center,
                y,
                xerr=[[center - lo], [hi - center]],
                fmt="o",
                color=teal,
                markersize=4,
                capsize=3,
                linewidth=1.5,
            )
            if metric == "delta":
                ax.text(lo - 1, y, f"+{center:.1f}", va="center", ha="right")
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == "__main__":
    main()

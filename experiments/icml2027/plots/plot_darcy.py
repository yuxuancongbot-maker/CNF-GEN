"""Plot the fixed Darcy report without accessing test fields or models."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    ink, muted, teal, gold, blue = "#122942", "#567286", "#00746E", "#B84C1D", "#4262AA"
    mpl.rcParams.update(
        {
            "font.size": 8.5,
            "text.color": ink,
            "pdf.fonttype": 42,
            "axes.labelcolor": ink,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.7, 2.74))
    fig.subplots_adjust(left=0.085, right=0.985, wspace=0.51, bottom=0.20, top=0.78)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=3, colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DCE4EA", linewidth=0.65)
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
    methods = ("standard", "matern8", "matern64")
    names = ("Standard", "Matérn 8", "Matérn 64")
    left.set_title("A   Far-field sensitivity", weight="bold", loc="left", pad=25)
    left.set_yscale("log")
    left.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
    left.yaxis.set_minor_locator(NullLocator())
    left.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
    left.set_xlabel("Geometric score before sampling")
    left.set_ylabel("Measured relative change", labelpad=1)
    for name, method, color, marker in zip(
        names, methods, (gold, teal, blue), ("s", "o", "^")
    ):
        rows = [row[method] for row in report["layouts"].values()]
        left.scatter(
            [r["geometry"] for r in rows],
            [r["far"] for r in rows],
            s=22,
            c=color,
            edgecolors="white",
            linewidths=0.45,
            marker=marker,
            label=name,
            alpha=0.88,
        )
    left.legend(
        loc="lower left",
        bbox_to_anchor=(-0.04, 1),
        frameon=False,
        ncol=3,
        borderpad=0,
        columnspacing=0.6,
        handletextpad=0.1,
        fontsize=8,
    )
    right.set_title("B   Predicting sample spread", weight="bold", loc="left", pad=25)
    rows = [report["groups"][k][m] for k in ("local", "random") for m in methods]
    y = [5.45, 4.45, 3.45, 2, 1, 0]
    right.set_ylim(-0.65, 6.1)
    right.set_xlim(0.14, 125)
    right.set_yticks(y, list(names) * 2)
    right.set_xticks([0.2, 1, 5, 20, 100], ["0.2", "1", "5", "20", "100"])
    right.set_xlabel("Absolute relative error of group mean (%)")
    right.axvline(5, color=muted, linestyle="--", lw=1)
    right.axhline(2.72, color="#DBE2E9", lw=0.8)
    for ypos, name in [(4.45, "Local"), (1, "Random")]:
        right.text(
            -0.32,
            ypos,
            name,
            va="center",
            ha="center",
            rotation=90,
            transform=right.get_yaxis_transform(),
            fontsize=8.4,
            weight="bold",
        )
    x = np.array([[r["pred_error"], r["null_error"]] for r in rows]) * 100
    for i, v in enumerate(y):
        right.plot(x[i], [v, v], color="#AEBCC6", lw=1.1, zorder=1)
    right.scatter(
        x[:, 0], y, s=24, marker="o", color=teal, label="With correction", zorder=2
    )
    right.scatter(
        x[:, 1],
        y,
        s=23,
        marker="D",
        edgecolors=gold,
        facecolors="white",
        label="No-change prediction",
        zorder=2,
    )
    right.legend(
        loc="lower left",
        bbox_to_anchor=(-0.05, 1),
        frameon=False,
        ncol=2,
        borderpad=0,
        columnspacing=0.5,
        handletextpad=0.1,
        fontsize=8,
    )
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Plot six-length transfer diagnostics from the stored reports."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


SOURCES = (
    ("darcy_dit", "Darcy  /  DiT"),
    ("darcy_mlp", "Darcy  /  MLP"),
    ("burgers_mlp", "Burgers  /  MLP"),
)
INK = "#122942"
GRAY = "#526A80"
TEAL = "#00746E"
ORANGE = "#B84C1D"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    lengths = [1, 2, 4, 8, 16, 64]
    mpl.rcParams.update(
        {
            "font.size": 8.3,
            "text.color": INK,
            "pdf.fonttype": 42,
            "axes.labelcolor": INK,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.7, 3.55), sharex=True)
    fig.subplots_adjust(
        left=0.104, right=0.98, top=0.875, bottom=0.20, wspace=0.28, hspace=0.24
    )
    for col, (name, title) in enumerate(SOURCES):
        data = json.loads((args.report_dir / f"{name}.json").read_text())
        rows = data["overall"]
        baseline = rows["point"]["mse"]
        far = np.array([rows[str(k)]["far"] for k in lengths])
        gain = np.array([100 * (1 - rows[str(k)]["mse"] / baseline) for k in lengths])
        assert set(data["choices"]) == {"1"}
        upper, lower = axes[:, col]
        upper.set_title(title, weight="bold", color=INK, pad=9)
        for axis in (upper, lower):
            axis.spines[:].set_visible(False)
            axis.tick_params(length=0, pad=3, colors=INK)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#DBE2E9", linewidth=0.6)
            axis.set_xscale("log", base=2)
            axis.set_xlim(0.77, 85)
            axis.axvspan(0.78, 1.3, color="#FBE6D9", zorder=0)
        upper.set_yscale("log")
        upper.plot(lengths, far, color=GRAY, lw=1.45, marker="o", ms=4)
        upper.scatter([1], far[:1], s=22, color=ORANGE, zorder=5)
        upper.set_ylim(1e-22, 1e-3)
        upper.set_yticks([1e-20, 1e-15, 1e-10, 1e-5])
        lower.axhline(0, color=GRAY, lw=0.9, ls="--")
        lower.plot(lengths, gain, color=TEAL, lw=1.6, marker="o", ms=4)
        lower.scatter([1], gain[:1], s=22, color=ORANGE, zorder=5)
        best = gain.argmax()
        lower.scatter(
            [lengths[best]],
            gain[best : best + 1],
            marker="*",
            s=85,
            color=TEAL,
            edgecolor="white",
            lw=0.55,
            zorder=6,
        )
        low, high = min(0, gain.min()), max(0, gain.max())
        lower.set_ylim(low - 0.1 * (high - low), high + 0.28 * (high - low))
        lower.set_xticks(lengths, list(map(str, lengths)))
        lower.text(
            lengths[best],
            gain[best] + 0.09 * (high - low),
            f"{gain[best]:+.2f}%",
            ha="center",
            color=TEAL,
            fontsize=8,
            weight="bold",
        )
    axes[0, 0].set_ylabel("Far change")
    axes[1, 0].set_ylabel("MSE reduction (%)")
    fig.text(0.54, 0.081, "Matérn length", ha="center", weight="bold")
    fig.text(
        0.26,
        0.018,
        "Orange band     Length selected by geometry",
        color=ORANGE,
        ha="center",
    )
    fig.text(
        0.76, 0.018, "Star     Largest mean MSE reduction", color=TEAL, ha="center"
    )
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == "__main__":
    main()

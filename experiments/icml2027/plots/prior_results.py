"""Regenerate the field and simulation tables and plot from the saved reports."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ARMS = ("zero", "unit", "scaled", "mean", "centered", "fm")
NAMES = (
    "Projected mean",
    "Unit Gaussian",
    "Scaled Gaussian",
    "FM mean",
    "FM mean + Gaussian",
    "FM ensemble",
)
METHODS = ("zero", "gauss", "fm", "velocity")
LABELS = (r"Constant $+H^2$", r"Linear Gaussian $+H^2$", r"FM $+H^2$", r"FM $+H^1$")
COLORS = ("#626b78", "#a64b1d", "#006962", "#5466a1")


def read(dir_, key):
    return json.loads((dir_ / (key + ".json")).read_text())


def fields(folder):
    lines = [
        r"\begin{center}\small",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Task & Output & MSE (\%) & Truth & Half pair & Raw ES & Relative ES & FM minus row, raw ES (95\% CI)\\",
        r"\midrule",
    ]
    for task, name, digits in (("darcy", "Darcy", 5), ("burgers", "Burgers", 3)):
        rows = read(folder, task)["full"]
        if task == "burgers":
            lines.append(r"\midrule")
        for arm, label in zip(ARMS, NAMES):
            r = rows[arm]
            values = [r["truth_distance"], r["pair_distance"] / 2, r["es"]]
            nums = [f"{v:.{digits}f}" for v in values]
            ci = "--"
            if arm != "fm":
                lo, hi = r["fm_minus_es"]["ci"]
                ci = f"$[{lo:+.{digits}f},{hi:+.{digits}f}]$"
            line = [
                name if arm == "zero" else "",
                label,
                f"{100 * r['mse']:.4f}",
                *nums,
                f"{r['rel_es']:.5f}",
                ci,
            ]
            lines.append(" & ".join(line) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}\end{center}"])
    return "\n".join(lines)


def motion(d):
    lines = [
        r"\begin{center}\small",
        r"\begin{tabular}{lrrrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{4}{c}{Any success (\%)} & \multicolumn{4}{c}{First passing plan (\%)} & Paths & Contact (\%)\\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Prefix & 1 & 2 & 5 & 10 & 1 & 2 & 5 & 10 & $k=10$ & All draws\\",
        r"\midrule",
    ]
    for key, label in zip(METHODS, LABELS):
        a = d[key]
        row = [label] + [
            f"{a['k' + str(k)][m] * 100:.1f}"
            for m in ("oracle", "screen")
            for k in (1, 2, 5, 10)
        ]
        row.extend([f"{a['k10']['paths']:.3f}", f"{100 * a['contact']:.2f}"])
        lines.append(" & ".join(row) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}\end{center}"])
    return "\n".join(lines)


def plot(d, out):
    plt.rcParams.update(
        {
            "font.size": 8.4,
            "pdf.fonttype": 42,
            "axes.labelcolor": "#193247",
            "text.color": "#193247",
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(1, 3, figsize=(7.35, 2.68), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.83, bottom=0.3, wspace=0.14)
    for col, (axis, m, title) in enumerate(
        zip(
            ax,
            ("oracle", "screen", "screen"),
            ("Any successful draw", "First passing plan", "First passing plan"),
        )
    ):
        ticks = ("1", "2", "5", "10") if col < 2 else ("100", "250", "500", "1000")
        budgets = (
            ("k1", "k2", "k5", "k10") if col < 2 else ("t0.1", "t0.25", "t0.5", "t1.0")
        )
        for j, (arm, label, color) in enumerate(zip(METHODS, LABELS, COLORS)):
            axis.plot(
                np.arange(4),
                [100 * d[arm][k][m] for k in budgets],
                lw=1.65,
                linestyle=("--", "-", "-", "-.")[j],
                marker=("s", "^", "o", "D")[j],
                markersize=4,
                markeredgewidth=0.6,
                markerfacecolor=color if j in (1, 2) else "white",
                color=color,
                label=label,
                zorder=(2, 5, 4, 3)[j],
            )
        axis.set_xticks(np.arange(4), ticks)
        axis.set_title(title, pad=7, fontsize=9.5)
        axis.set_xlabel("Draw budget" if col < 2 else "Planning budget (ms)")
        axis.set_ylim(0, 60)
        axis.set_xlim(-0.18, 3.22)
        axis.set_yticks(range(0, 61, 10))
        axis.tick_params(length=0, pad=4, colors="#4d5e72")
        for side in ("bottom", "left"):
            axis.spines[side].set_color("#cad5dc")
        axis.grid(axis="y", color="#e2e8ed", lw=0.65)
        axis.set_axisbelow(True)
    ax[0].set_ylabel("Successful scenes (%)")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.51, -0.012),
        columnspacing=2,
    )
    fig.savefig(out, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    d = read(args.input, "franka")
    for name, body in (
        ("prior_fields", fields(args.input)),
        ("prior_motion", motion(d)),
    ):
        (args.output / f"text/{name}.tex").write_text(body + "\n")
    plot(d, args.output / "figures/obstacles.pdf")

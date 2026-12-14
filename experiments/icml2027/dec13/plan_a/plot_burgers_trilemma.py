"""Plot Burgers spread collapse and the ES-MSE-PDE trade-off from Plan A audit."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "burgers_audit.json"
OUT = ROOT / "fig_burgers_trilemma.pdf"


def main():
    data = json.loads(AUDIT.read_text())
    arms = data["arms"]
    sweep = data["alpha_sweep"]
    gt_pde = data["gt_pde"]["pde_canon"]

    ink, muted, teal, orange, blue = "#122942", "#567286", "#00746E", "#B84C1D", "#4262AA"
    mpl.rcParams.update(
        {
            "font.size": 8.3,
            "text.color": ink,
            "pdf.fonttype": 42,
            "axes.labelcolor": ink,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.7, 2.58), width_ratios=[1.05, 1.15])
    fig.subplots_adjust(left=0.145, right=0.985, top=0.84, bottom=0.19, wspace=0.32)

    # Panel A: Half-pair spread (unbiased) across pipeline stages
    order = [
        ("noproj", "No projection\n(violates anchors)", muted),
        ("terminal_qr", "Terminal QR", blue),
        ("eci_m1", "ECI-M1", blue),
        ("stepwise_qr", "Stepwise QR", teal),
        ("rescaled_biased", "Rescaled FM\n(α ≈ 6.4)", orange),
        ("scaled_gauss_biased", "Scaled Gauss", "#8A6D3B"),
    ]
    y = np.arange(len(order))[::-1]
    spreads = [arms[k]["half_pair_unbiased"] for k, _, _ in order]
    pdes = [arms[k]["pde_canon"] for k, _, _ in order]
    colors = [c for _, _, c in order]
    labels = [lbl for _, lbl, _ in order]

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.set_axisbelow(True)

    ax1.tick_params(length=0, pad=3, colors=ink)
    ax1.grid(axis="x", color="#DCE4EA", linewidth=0.6)
    ax1.barh(y, spreads, height=0.58, color=colors, alpha=0.90)
    ax1.set_yticks(y, labels, fontsize=7.6)
    ax1.set_xlim(0, 19.5)
    ax1.set_xticks([0, 5, 10, 15])
    ax1.set_xlabel("Unbiased half-pair spread (unobserved)")
    ax1.set_title("A   Spread collapse from projection", weight="bold", loc="left", pad=10, fontsize=8.9)

    for yi, sp, pd in zip(y, spreads, pdes):
        ax1.text(
            sp + 0.35,
            yi,
            f"{sp:.2f} (PDE {pd:.1f})",
            va="center",
            ha="left",
            fontsize=7.1,
            color=ink,
        )
    ax1.annotate(
        "−84.9% spread\nin 1 QR solve",
        xy=(8.4, 4.0),
        xytext=(11.0, 2.85),
        fontsize=7.2,
        color=ink,
        weight="bold",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=muted, lw=0.9, connectionstyle="arc3,rad=0.18"),
    )

    # Panel B: ES vs Canonical PDE residual along alpha sweep
    ax2.tick_params(length=2, pad=3, colors=ink)
    ax2.grid(color="#DCE4EA", linewidth=0.6)

    es_vals = [row["raw_es_unbiased"] for row in sweep]
    pde_vals = [row["pde_canon"] for row in sweep]

    ax2.plot(es_vals, pde_vals, color=teal, lw=1.8, zorder=2, label="Stepwise FM rescaled (α)")
    ax2.scatter(es_vals[:-2], pde_vals[:-2], s=26, color=teal, edgecolors="white", linewidths=0.5, zorder=3)
    ax2.scatter([es_vals[-2]], [pde_vals[-2]], s=44, color=orange, edgecolors="white", linewidths=0.6, zorder=4)
    ax2.scatter([es_vals[-1]], [pde_vals[-1]], s=46, color=orange, marker="D", edgecolors="white", linewidths=0.6, zorder=4)

    sg = arms["scaled_gauss_unbiased"]
    mg = arms["fm_mean_gauss_unbiased"]
    ax2.scatter([sg["raw_es_unbiased"]], [sg["pde_canon"]], s=46, marker="s", color="#8A6D3B", edgecolors="white", linewidths=0.5, zorder=4, label="Scaled Gauss (unb.)")
    ax2.scatter([mg["raw_es_unbiased"]], [mg["pde_canon"]], s=50, marker="^", color=blue, edgecolors="white", linewidths=0.5, zorder=4, label="FM mean + Gauss (unb.)")

    ax2.axhline(gt_pde, color=muted, ls="--", lw=0.9)
    ax2.text(20.65, gt_pde + 0.35, f"GT PDE = {gt_pde:.2f}", ha="right", va="bottom", fontsize=7.0, color=muted)

    ann = {
        "0.0": ("α=0\n(0.81%)", (0.0, 2.3), "center"),
        "1.0": ("α=1\n(0.85%)", (0.05, 2.4), "center"),
        "2.0": ("α=2\n(0.97%)", (0.05, -2.5), "center"),
        "3.0": ("α=3", (-0.15, -2.1), "center"),
        "4.0": ("α=4", (-0.42, -1.6), "right"),
        "alpha_biased": ("$\\alpha_b\\approx 6.4$\n(2.43%)", (0.95, -1.8), "left"),
        "alpha_unbiased": ("$\\alpha_u\\approx 7.4$ (3.01%)", (0.30, 1.9), "left"),
    }
    for row in sweep:
        k = row["label"]
        if k in ann:
            txt, (dx, dy), ha = ann[k]
            ax2.annotate(
                txt,
                xy=(row["raw_es_unbiased"], row["pde_canon"]),
                xytext=(row["raw_es_unbiased"] + dx, row["pde_canon"] + dy),
                fontsize=6.9,
                color=orange if "alpha" in k else ink,
                ha=ha,
                va="center",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6),
            )

    ax2.set_xlim(15.65, 20.95)
    ax2.set_ylim(-0.4, 23.0)
    ax2.set_xlabel("Unbiased raw energy score (← better)")
    ax2.set_ylabel("Canonical PDE residual (↓)")
    ax2.set_title("B   ES vs. PDE residual (draw MSE)", weight="bold", loc="left", pad=10, fontsize=8.9)
    ax2.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=6.9,
        handletextpad=0.35,
        borderpad=0.35,
    )

    fig.savefig(OUT)
    plt.close(fig)
    print("Saved", OUT)


if __name__ == "__main__":
    main()

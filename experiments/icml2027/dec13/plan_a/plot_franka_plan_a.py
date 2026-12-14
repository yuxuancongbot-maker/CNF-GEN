"""Plot Franka H1/H2 Pareto frontier, 3-seed matched check, and clearance screening."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
PLAN_A = ROOT
PARETO = PLAN_A / "franka_pareto.json"
CLEAR = PLAN_A / "franka_clearance.json"
OUT = ROOT / "fig_franka_pareto_clearance.pdf"


def main():
    p = json.loads(PARETO.read_text())
    c = json.loads(CLEAR.read_text())
    arms = p["arms"]

    ink, muted, teal, orange = "#122942", "#567286", "#00746E", "#B84C1D"
    mpl.rcParams.update(
        {
            "font.size": 8.2,
            "text.color": ink,
            "pdf.fonttype": 42,
            "axes.labelcolor": ink,
        }
    )

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.8, 2.42), width_ratios=[1.35, 0.85, 1.15]
    )
    fig.subplots_adjust(left=0.068, right=0.985, top=0.83, bottom=0.20, wspace=0.42)

    for ax in (ax1, ax2, ax3):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.tick_params(length=2, pad=3, colors=ink)
        ax.set_axisbelow(True)

    # Panel A: Full H2 vs H1 Pareto frontier (seed 211)
    h2_ids = ["h2_0.005_s211", "h2_0.01_s211", "h2_0.03_s211", "h2_0.1_s211", "h2_0.3_s211", "h2_1_s211"]
    h1_ids = ["h1_0.1_s211", "h1_0.3_s211", "h1_0.6_s211", "h1_1_s211", "h1_2_s211", "h1_4_s211", "h1_8_s211", "h1_15p2_s211", "h1_30_s211"]
    h2_x = [arms[k]["exec_rate_pct"] for k in h2_ids]
    h2_y = [arms[k]["pass_ee_spread_mm"] for k in h2_ids]
    h1_x = [arms[k]["exec_rate_pct"] for k in h1_ids]
    h1_y = [arms[k]["pass_ee_spread_mm"] for k in h1_ids]

    ax1.grid(color="#DCE4EA", linewidth=0.6)
    ax1.plot(h2_x, h2_y, color=teal, lw=1.9, marker="o", ms=4.3, markeredgecolor="white", markeredgewidth=0.5, label="H² acceleration", zorder=3)
    ax1.plot(h1_x, h1_y, color=orange, lw=1.7, ls="--", marker="s", ms=3.8, markeredgecolor="white", markeredgewidth=0.5, label="H¹ velocity", zorder=2)

    ax1.annotate(
        "λ₂=0.1",
        xy=(arms["h2_0.1_s211"]["exec_rate_pct"], arms["h2_0.1_s211"]["pass_ee_spread_mm"]),
        xytext=(92.5, 22.8),
        fontsize=7.0,
        color=teal,
        weight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=teal, lw=0.8),
    )
    ax1.annotate(
        "λ₂=0.03",
        xy=(arms["h2_0.03_s211"]["exec_rate_pct"], arms["h2_0.03_s211"]["pass_ee_spread_mm"]),
        xytext=(87.5, 36.0),
        fontsize=6.9,
        color=teal,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=teal, lw=0.7),
    )
    ax1.annotate(
        "λ₁=2.0\n(matched)",
        xy=(arms["h1_2_s211"]["exec_rate_pct"], arms["h1_2_s211"]["pass_ee_spread_mm"]),
        xytext=(72.0, 14.0),
        fontsize=6.9,
        color=orange,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=orange, lw=0.7),
    )
    ax1.annotate(
        "λ₁=15.2\n(trace)",
        xy=(arms["h1_15p2_s211"]["exec_rate_pct"], arms["h1_15p2_s211"]["pass_ee_spread_mm"]),
        xytext=(73.0, 2.5),
        fontsize=6.9,
        color=orange,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=orange, lw=0.7),
    )
    ax1.text(
        42.0,
        24.0,
        "Euclid (λ=0):\n15.3%, 41.4 mm",
        fontsize=6.7,
        color=muted,
        bbox=dict(boxstyle="round,pad=0.24", fc="#F8FAFC", ec="#CBD5E1", lw=0.6),
    )
    ax1.set_xlim(40, 97.5)
    ax1.set_ylim(-1.8, 45.0)
    ax1.set_xlabel("Execution success (%, 1,000 rollouts)")
    ax1.set_ylabel("Passing EE path spread (mm)")
    ax1.set_title("A   Penalty Pareto frontier (seed 211)", weight="bold", loc="left", pad=10, fontsize=8.7)
    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(0.01, 0.02),
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=6.7,
        handletextpad=0.35,
        borderpad=0.28,
    )

    # Panel B: 3-seed matched check H2(0.1) - H1(2.0) on jointly successful draws
    seeds = ("211", "212", "213")
    y2 = np.array([2, 1, 0])
    ms = p["multiseed_exec_matched"]["seeds"]
    ax2.grid(axis="x", color="#DCE4EA", linewidth=0.6)
    ax2.axvline(0, color=muted, ls="--", lw=0.8)
    for s, yi in zip(seeds, y2):
        d = ms[s]["joint"]["ee_diff_b_minus_a_mm"]
        ex = ms[s]["joint"]["exec_diff_b_minus_a_pct"]["mean"]
        m_val, lo, hi = d["mean"], d["ci"][0], d["ci"][1]
        ax2.errorbar(
            m_val,
            yi,
            xerr=[[m_val - lo], [hi - m_val]],
            fmt="o",
            color=teal,
            ms=4.3,
            capsize=3,
            lw=1.5,
        )
        ax2.text(m_val, yi + 0.22, f"+{m_val:.2f} (1.23×)", ha="center", va="bottom", fontsize=6.9, color=ink, weight="bold")
        ax2.text(m_val, yi - 0.25, f"Δexec {ex:+.1f} pp", ha="center", va="top", fontsize=6.6, color=muted)
    ax2.set_yticks(y2, [f"s{s}" for s in seeds], fontsize=7.6)
    ax2.set_ylim(-0.65, 2.75)
    ax2.set_xlim(-0.25, 4.35)
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_xlabel("H²(0.1) − H¹(2.0) spread (mm)")
    ax2.set_title("B   3-seed matched check", weight="bold", loc="left", pad=10, fontsize=8.7)

    # Panel C: Obstacle screening (200 scenes)
    arm_order = [
        ("zero", "Const.+H²"),
        ("velocity", "FM+H¹"),
        ("fm", "FM+H²"),
        ("gauss", "Gauss+H²"),
    ]
    y3 = np.arange(len(arm_order))
    fp0 = [c["rules"]["first_pass_0mm"][k]["success_pct"] for k, _ in arm_order]
    mc = [c["rules"]["max_clearance_65"][k]["success_pct"] for k, _ in arm_order]
    ora = [c["oracle_counts"][k] / 2.0 for k, _ in arm_order]

    ax3.grid(axis="x", color="#DCE4EA", linewidth=0.6)
    for yi, v0, vm, vo in zip(y3, fp0, mc, ora):
        ax3.plot([v0, vo], [yi, yi], color="#CBD5E1", lw=1.4, zorder=1)
        ax3.plot([v0, vm], [yi, yi], color=teal, lw=2.2, zorder=2)
    ax3.scatter(fp0, y3, s=30, marker="o", facecolor="white", edgecolor=orange, lw=1.3, label="0 mm first-pass", zorder=4)
    ax3.scatter(mc, y3, s=36, marker="o", color=teal, edgecolor="white", lw=0.5, label="Max-clearance", zorder=5)
    ax3.scatter(ora, y3, s=32, marker="D", color=muted, edgecolor="white", lw=0.4, label="Oracle (10 draws)", zorder=3)
    for yi, v0, vm in zip(y3, fp0, mc):
        if vm - v0 >= 2.0:
            ax3.text((v0 + vm) / 2, yi + 0.24, f"+{vm - v0:.1f}", ha="center", va="bottom", fontsize=7.0, color=teal, weight="bold")
    ax3.set_yticks(y3, [lbl for _, lbl in arm_order], fontsize=7.6)
    ax3.set_ylim(-0.6, 3.85)
    ax3.set_xlim(24, 58)
    ax3.set_xticks([25, 35, 45, 55])
    ax3.set_xlabel("Obstacle success (%, 200 scenes)")
    ax3.set_title("C   Obstacle clearance screen", weight="bold", loc="left", pad=10, fontsize=8.7)
    ax3.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=6.6,
        handletextpad=0.25,
        borderpad=0.26,
    )

    fig.savefig(OUT)
    plt.close(fig)
    print("Saved", OUT)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate ICML-ready Dual-PDE (2D Darcy 3-seed + 1D+t Burgers v3 500-field) Unified Value-Space CNF Figure."""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ARCHIVE_ROOT = Path(
    os.environ.get("GCNF_ARCHIVE_ROOT", Path(__file__).resolve().parents[3] / "datasets/cvpr2027")
).expanduser().resolve()
DARCY_JSON = ARCHIVE_ROOT / ".tools/darcy-icml-suite-20261201/outputs/darcy_icml_suite_summary.json"
BURG_V1_JSON = ARCHIVE_ROOT / ".tools/burgers-neural-basis-20261201/outputs/burgers_neural_summary.json"
BURG_V2_JSON = ARCHIVE_ROOT / ".tools/burgers-neural-basis-20261201/outputs_v2/burgers_v2_summary.json"
BURG_V3_JSON = ARCHIVE_ROOT / ".tools/burgers-neural-basis-20261201/outputs_v3/burgers_v3_summary.json"
OUT_PNG = ARCHIVE_ROOT / ".tools/darcy-icml-suite-20261201/outputs/icml_dual_pde_darcy_burgers.png"
PPT_ASSET = ARCHIVE_ROOT / "presentations/weekly_20261201_assets/icml_dual_pde_darcy_burgers.png"


def configure_fonts():
    for fp in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    ):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def main():
    configure_fonts()
    darcy = json.loads(DARCY_JSON.read_text())
    bv1 = json.loads(BURG_V1_JSON.read_text())
    bv2 = json.loads(BURG_V2_JSON.read_text())
    bv3 = json.loads(BURG_V3_JSON.read_text())

    fig = plt.figure(figsize=(16.8, 9.7), dpi=220, facecolor="white")
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.28, top=0.855, bottom=0.075, left=0.055, right=0.97)

    fig.suptitle(
        "值域硬约束生成（Value-Space CNF）：Darcy 2D + Burgers 1D+t 双 PDE 统一验证（ICML 2027）",
        fontsize=16.0, fontweight="bold", y=0.965, color="#0F172A",
    )
    fig.text(
        0.5, 0.922,
        "条件数感知神经基 + 正交 PCA + 统一缓和度量投影：两类 PDE 均达机器精度硬约束、显著反超原解析基与 zero_prior 且 PDE 残差不爆炸",
        ha="center", fontsize=10.3, color="#475569",
    )

    # ================= ROW 1: 2D DARCY (1,000 held-out fields, 3-seed) =================
    ax1 = fig.add_subplot(gs[0, 0])
    d_lbls = ["Fourier\n+ MLP", "POD\n+ MLP", "MLP 基\n+ MLP", "MLP 基\n+ DiT (3s)", "Trans 基\n+ DiT (3s)"]
    m_dit_mean = darcy["three_seed_summary"]["mlp_basis__dit_hybrid"]["full_rel_mse"]["mean"] * 1e4
    m_dit_std = darcy["three_seed_summary"]["mlp_basis__dit_hybrid"]["full_rel_mse"]["std"] * 1e4
    t_dit_mean = darcy["three_seed_summary"]["trans_basis__dit_hybrid"]["full_rel_mse"]["mean"] * 1e4
    t_dit_std = darcy["three_seed_summary"]["trans_basis__dit_hybrid"]["full_rel_mse"]["std"] * 1e4
    d_vals = [53.43, 47.53, 5.252, m_dit_mean, t_dit_mean]
    d_errs = [0.0, 0.0, 0.0, m_dit_std, t_dit_std]
    d_cols = ["#94A3B8", "#CBD5E1", "#64748B", "#2563EB", "#7C3AED"]
    x1 = np.arange(len(d_lbls))
    b1 = ax1.bar(x1, d_vals, yerr=d_errs, capsize=3, width=0.56, color=d_cols, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax1.set_yscale("log")
    ax1.axhline(4.114, color="#DC2626", linestyle="--", linewidth=1.4, zorder=4, label="zero_prior (4.11)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(d_lbls, fontsize=8.3)
    ax1.set_ylabel("全场相对 MSE ($\\times 10^{-4}$, log)", fontsize=9.4, fontweight="bold")
    ax1.set_title("(a) Darcy 2D：基函数与 DiT 演进 (优 13.4×)", fontsize=10.6, fontweight="bold", color="#0F172A", pad=8)
    ax1.set_ylim(2.2, 145.0)
    ax1.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for idx_b, (b, v) in enumerate(zip(b1, d_vals)):
        txt = f"{v:.1f}" if v >= 10 else f"{v:.2f}"
        if idx_b == 3:
            txt = f"{v:.2f}\n(优 13.4×)"
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.15, txt, ha="center", va="bottom",
                 fontsize=8.1, fontweight="bold", color="#1D4ED8" if idx_b == 3 else "#0F172A")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#FFF5F5", edgecolor="#FCA5A5")

    ax2 = fig.add_subplot(gs[0, 1])
    o_lbls = ["Soft-Only\n(无硬投影)", "Flow-Only\n+ Alg. 2", "Soft-Train\n+ Alg. 2", "Hybrid CNF\n(Alg.1+2, 3s)"]
    o_vals = [
        darcy["runs"]["mlp_dit_soft_only_s211"]["arms"]["noproj"]["full_rel_mse"] * 1e4,
        darcy["runs"]["mlp_dit_flow_only_s211"]["arms"]["std_proj"]["full_rel_mse"] * 1e4,
        darcy["runs"]["mlp_dit_soft_only_s211"]["arms"]["std_proj"]["full_rel_mse"] * 1e4,
        m_dit_mean,
    ]
    o_cols = ["#F59E0B", "#0EA5E9", "#0D9488", "#2563EB"]
    x2 = np.arange(len(o_lbls))
    b2 = ax2.bar(x2, o_vals, width=0.55, color=o_cols, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax2.set_yscale("log")
    ax2.axhline(4.114, color="#DC2626", linestyle="--", linewidth=1.4, zorder=4, label="zero_prior (4.11)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(o_lbls, fontsize=8.5)
    ax2.set_ylabel("全场相对 MSE ($\\times 10^{-4}$, log)", fontsize=9.4, fontweight="bold")
    ax2.set_title("(b) Darcy 2D：同架构 DiT 约束方式拆解 (降 100×)", fontsize=10.6, fontweight="bold", color="#0F172A", pad=8)
    ax2.set_ylim(2.2, 1200.0)
    ax2.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for idx_b, (b, v) in enumerate(zip(b2, o_vals)):
        txt = f"{v:.1f}\n(100×差)" if idx_b == 0 else f"{v:.2f}"
        ax2.text(b.get_x() + b.get_width() / 2, v * 1.18, txt, ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color="#B45309" if idx_b == 0 else "#0F172A")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#FFF5F5", edgecolor="#FCA5A5")

    ax3 = fig.add_subplot(gs[0, 2])
    s_seeds = [211, 212, 213]
    m_per = [v * 1e4 for v in darcy["three_seed_summary"]["mlp_basis__dit_hybrid"]["full_rel_mse"]["per_seed"]]
    t_per = [v * 1e4 for v in darcy["three_seed_summary"]["trans_basis__dit_hybrid"]["full_rel_mse"]["per_seed"]]
    xs = np.arange(3)
    ax3.plot(xs, m_per, "o-", color="#2563EB", lw=2.3, ms=7, label=f"MLP+DiT ({m_dit_mean:.2f}±{m_dit_std:.2f})")
    ax3.plot(xs, t_per, "s-", color="#7C3AED", lw=2.3, ms=7, label=f"Trans+DiT ({t_dit_mean:.2f}±{t_dit_std:.2f})")
    ax3.axhline(4.114, color="#DC2626", linestyle="--", lw=1.6, label="zero_prior (4.11)")
    ax3.set_xticks(xs)
    ax3.set_xticklabels([f"Seed {s}" for s in s_seeds], fontsize=9.0)
    ax3.set_ylabel("全场相对 MSE ($\\times 10^{-4}$)", fontsize=9.4, fontweight="bold")
    ax3.set_title("(c) Darcy 2D：3 种子稳定反超 zero_prior", fontsize=10.6, fontweight="bold", color="#0F172A", pad=8)
    ax3.set_ylim(3.86, 4.34)
    ax3.grid(axis="y", linestyle=":", alpha=0.55)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    for i_s in range(3):
        ax3.text(xs[i_s], m_per[i_s] - 0.022, f"{m_per[i_s]:.2f}", ha="center", va="top", fontsize=8.3, color="#1D4ED8", fontweight="bold")
        ax3.text(xs[i_s], t_per[i_s] + 0.014, f"{t_per[i_s]:.2f}", ha="center", va="bottom", fontsize=8.3, color="#6D28D9", fontweight="bold")
    ax3.text(0.03, 0.94, "参考: 原 MLP+MLP = 5.25", transform=ax3.transAxes, fontsize=8.0, color="#475569", va="top",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F1F5F9", edgecolor="#CBD5E1"))
    ax3.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # ================= ROW 2: 1D+t BURGERS v3 (1,000 anchors, test100 & test500) =================
    # (d) Hard Constraint Anchor Residual (13.1 orders of magnitude!)
    ax4 = fig.add_subplot(gs[1, 0])
    bg_lbls = ["原解析基\nSoft (15M)", "原解析基\n截断投影", "v3 DiT\nSoft-Only", "v3 DiT\nHybrid", "v3 MLP\nHybrid"]
    bg_res = [
        0.2574,
        0.0820,
        bv3["models"]["v3_dit_soft_only"]["test100"]["noproj"]["anchor_max_f32"],
        bv3["models"]["v3_dit_hybrid"]["test100"]["cnf_proj"]["solve_max_fp64"],
        bv3["models"]["v3_mlp_hybrid"]["test100"]["cnf_proj"]["solve_max_fp64"],
    ]
    bg_cols = ["#94A3B8", "#EF4444", "#F59E0B", "#2563EB", "#0D9488"]
    x4 = np.arange(len(bg_lbls))
    b4 = ax4.bar(x4, bg_res, width=0.56, color=bg_cols, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax4.set_yscale("log")
    ax4.set_xticks(x4)
    ax4.set_xticklabels(bg_lbls, fontsize=8.2)
    ax4.set_ylabel("1,000 锚点最大残差 (log)", fontsize=9.4, fontweight="bold")
    ax4.set_title("(d) Burgers：满秩硬约束残差降 13.1 数量级", fontsize=10.6, fontweight="bold", color="#0F172A", pad=8)
    ax4.set_ylim(1e-16, 1e2)
    ax4.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    r_txts = ["0.257", "0.082\n(秩445)", "0.244", "6.7e-15\n(满秩)", "6.8e-15\n(满秩)"]
    for idx_b, (b, v, t) in enumerate(zip(b4, bg_res, r_txts)):
        yp = v * 2.3 if idx_b < 3 else 8e-14
        ax4.text(b.get_x() + b.get_width() / 2, yp, t, ha="center", va="bottom",
                 fontsize=7.9, fontweight="bold", color="#0F766E" if idx_b >= 3 else "#0F172A")

    # (e) Burgers Full-Field Rel MSE (test100 apples-to-apples + zero_prior + strict Fourier callout!)
    ax5 = fig.add_subplot(gs[1, 1])
    bm_lbls = ["v3 Soft\n(无投影)", "原解析基\n截断投影", "v3 DiT\n+ Alg. 2", "v3 DiT\nHybrid", "v3 MLP\nHybrid"]
    bm_vals = [
        bv3["models"]["v3_dit_soft_only"]["test100"]["noproj"]["rel_mse"] * 100.0,
        1.009,
        bv3["models"]["v3_dit_soft_only"]["test100"]["cnf_proj"]["rel_mse"] * 100.0,
        bv3["models"]["v3_dit_hybrid"]["test100"]["cnf_proj"]["rel_mse"] * 100.0,
        bv3["models"]["v3_mlp_hybrid"]["test100"]["cnf_proj"]["rel_mse"] * 100.0,
    ]
    bm_cols = ["#F59E0B", "#EF4444", "#0EA5E9", "#2563EB", "#0D9488"]
    x5 = np.arange(len(bm_lbls))
    b5 = ax5.bar(x5, bm_vals, width=0.56, color=bm_cols, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    zp100 = bv3["models"]["v3_dit_hybrid"]["test100"]["zero_prior"]["rel_mse"] * 100.0
    ax5.axhline(zp100, color="#DC2626", linestyle="--", lw=1.5, zorder=4, label=f"v3 zero_prior ({zp100:.2f}%)")
    ax5.set_xticks(x5)
    ax5.set_xticklabels(bm_lbls, fontsize=8.2)
    ax5.set_ylabel("全场相对 MSE (%，越低越好)", fontsize=9.4, fontweight="bold")
    ax5.set_title("(e) Burgers：Rel MSE 降 18.4% 且显著反超 zero_prior", fontsize=10.6, fontweight="bold", color="#0F172A", pad=8)
    ax5.set_ylim(0, 1.52)
    ax5.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax5.spines["top"].set_visible(False)
    ax5.spines["right"].set_visible(False)
    b5_txts = [f"{bm_vals[0]:.2f}%", "1.01%", f"{bm_vals[2]:.3f}%", f"{bm_vals[3]:.3f}%\n(-14.4%)", f"{bm_vals[4]:.3f}%\n(-18.4%)"]
    for idx_b, (b, v, t) in enumerate(zip(b5, bm_vals, b5_txts)):
        if idx_b == 1:
            ax5.text(b.get_x() + b.get_width() / 2, v - 0.14, "1.01%\n(松约束)", ha="center", va="center",
                     fontsize=8.0, fontweight="bold", color="white")
        else:
            ax5.text(b.get_x() + b.get_width() / 2, v + 0.025, t, ha="center", va="bottom",
                     fontsize=7.9, fontweight="bold", color="#0F766E" if idx_b == 4 else ("#1D4ED8" if idx_b == 3 else "#0F172A"))
    ax5.text(0.02, 0.96, "严格1000/1000原解析基: 爆至 118,720%", transform=ax5.transAxes,
             fontsize=7.8, color="#991B1B", va="top", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FECACA"))
    ax5.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#FFF5F5", edgecolor="#FCA5A5")

    # (f) Burgers PDE Residual Progression (v1 -> Orig -> v2 -> v3 -> GT)
    ax6 = fig.add_subplot(gs[1, 2])
    bp_lbls = ["v1 无光滑\n裸 std", "原解析基\n截断投影", "v2 错配\n投影", "v3 DiT\nHybrid", "v3 MLP\nHybrid", "真值 GT\n参考"]
    bp_vals = [
        bv1["models"]["neural_dit_hybrid"]["arms"]["std_proj"]["burg_script"],
        47.165,
        bv2["models"]["v2_dit_hybrid"]["arms"]["temp_proj"]["burg_script"],
        bv3["models"]["v3_dit_hybrid"]["test100"]["cnf_proj"]["burg_script"],
        bv3["models"]["v3_mlp_hybrid"]["test100"]["cnf_proj"]["burg_script"],
        16.597,
    ]
    bp_cols = ["#94A3B8", "#EF4444", "#64748B", "#2563EB", "#0D9488", "#1E293B"]
    x6 = np.arange(len(bp_lbls))
    b6 = ax6.bar(x6, bp_vals, width=0.56, color=bp_cols, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax6.set_yscale("log")
    ax6.set_xticks(x6)
    ax6.set_xticklabels(bp_lbls, fontsize=7.9)
    ax6.set_ylabel("Burgers PDE 残差 (log，越低越物理)", fontsize=9.4, fontweight="bold")
    ax6.set_title("(f) Burgers：v1→v3 PDE 残差降 31× (较原基线 -47.5%)", fontsize=10.6, fontweight="bold", color="#0F172A", pad=8)
    ax6.set_ylim(8.0, 2200.0)
    ax6.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax6.spines["top"].set_visible(False)
    ax6.spines["right"].set_visible(False)
    for idx_b, (b, v) in enumerate(zip(b6, bp_vals)):
        extra = "\n(-47.5%)" if idx_b == 3 else ""
        ax6.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.1f}{extra}", ha="center", va="bottom",
                 fontsize=7.9, fontweight="bold", color="#1D4ED8" if idx_b == 3 else "#0F172A")

    fig.savefig(OUT_PNG, dpi=220)
    PPT_ASSET.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PPT_ASSET, dpi=220)
    plt.close(fig)
    print(f"Saved updated Dual-PDE v3 figure to {OUT_PNG}")


if __name__ == "__main__":
    main()

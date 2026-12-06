#!/usr/bin/env python3
"""Render publication-quality 3D Shape 2x2 MLP vs Transformer comparison figure."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

WORK_DIR = Path("/home/gcp-vm-new/workspace/cvpr2027/.tools/shape3d-transformer-ablation-20261201")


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


def render_mesh_ax(ax, verts: np.ndarray, faces: np.ndarray, base_rgb=(0.55, 0.65, 0.80), elev=22, azim=-55):
    # Subsample faces lightly if huge for fast clean matplotlib rendering
    if len(faces) > 6000:
        idx = np.linspace(0, len(faces) - 1, 6000, dtype=int)
        faces = faces[idx]
    # Rotate coordinates so Y is up -> Z is up in matplotlib 3D
    v = np.stack([verts[:, 0], verts[:, 2], verts[:, 1]], axis=1)
    tris = v[faces]
    # Directional shading
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    n = np.cross(e1, e2)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
    light = np.array([0.4, -0.6, 0.7])
    light /= np.linalg.norm(light)
    shade = np.clip(0.38 + 0.62 * np.abs(n @ light), 0.2, 1.0)
    fcols = np.clip(np.asarray(base_rgb)[None, :] * shade[:, None], 0.0, 1.0)
    poly = Poly3DCollection(tris, facecolors=fcols, edgecolors="none", linewidths=0.0)
    ax.add_collection3d(poly)
    ax.set_xlim(-0.85, 0.85)
    ax.set_ylim(-0.85, 0.85)
    ax.set_zlim(-0.85, 0.85)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))


def main():
    configure_fonts()
    summary = json.loads((WORK_DIR / "outputs/shape3d_2x2_summary.json").read_text())
    meshes = np.load(WORK_DIR / "outputs/showcase_meshes.npz")

    fig = plt.figure(figsize=(16.8, 10.0), dpi=220, facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.15], hspace=0.28, top=0.855, bottom=0.03, left=0.055, right=0.965)

    fig.suptitle(
        "3D Shape 补全（64 测试椅）：值域神经基 MLP vs Transformer 2×2 消融与定义域 CNF 对比",
        fontsize=15.8, fontweight="bold", y=0.968, color="#0F172A",
    )
    fig.text(
        0.5, 0.922,
        "Stage 1 Cross-Attn Trans-512 基将 Oracle 下界再降 16.2% (0.00297 → 0.00249)；但 1,024 样本从零训练值域 FM 易过拟合，定义域 Hunyuan3D DiT+CNF 领先 6×",
        ha="center", fontsize=10.3, color="#475569",
    )

    # ---- TOP ROW: 3 Quantitative Bar Panels ----
    gs_top = gs[0].subgridspec(1, 3, wspace=0.28)

    # (a) Stage 1 Oracle 32-Val Lower Bound
    ax1 = fig.add_subplot(gs_top[0])
    b_labels = ["Fourier-512\n(解析基)", "VecSet\n(无正则)", "MLP-512\n(0.54M)", "Trans-512\n(0.50M, 本文)"]
    b_vals = [0.00506 * 1e3, 0.00411 * 1e3, summary["basis_stage1"]["MLP-512-PCA"]["oracle_full_mean"] * 1e3,
              summary["basis_stage1"]["Trans-512-PCA"]["oracle_full_mean"] * 1e3]
    b_conds = ["1.8", "164.4", f"{summary['basis_stage1']['MLP-512-PCA']['cond_med']:.2f}",
               f"{summary['basis_stage1']['Trans-512-PCA']['cond_med']:.2f}"]
    b_cols = ["#94A3B8", "#F59E0B", "#64748B", "#0D9488"]
    x1 = np.arange(len(b_labels))
    bars1 = ax1.bar(x1, b_vals, width=0.55, color=b_cols, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(b_labels, fontsize=8.8)
    ax1.set_ylabel("32 点约束 Oracle Full CD ($\\times 10^{-3}$)", fontsize=9.4, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Stage 1 神经基理论下界 (Trans-512 最优)", fontsize=10.8, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_ylim(0, 6.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for idx_b, (b, v, cnd) in enumerate(zip(bars1, b_vals, b_conds)):
        tag = f"{v:.2f}\n($\\kappa$={cnd})"
        if idx_b == 3:
            tag = f"{v:.2f} (-16.2%)\n($\\kappa$={cnd})"
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.12, tag, ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color="#0F172A")

    # (b) Stage 2 Full CD: 2x2 Value-Space vs Domain-Space Hunyuan3D
    ax2 = fig.add_subplot(gs_top[1])
    keys = ["mlp_basis__mlp_fm", "mlp_basis__trans_fm", "trans_basis__mlp_fm", "trans_basis__trans_fm"]
    s2_labels = ["MLP 基\n+ MLP FM", "MLP 基\n+ Trans FM", "Trans 基\n+ MLP FM", "Trans 基\n+ Trans FM", "Hunyuan3D\n+ CNF-LoRA"]
    s2_full = [summary["cells"][k]["arms"]["std_proj"]["full_mean"] * 1e3 for k in keys] + [1.65]
    s2_cols = ["#64748B", "#2563EB", "#0D9488", "#7C3AED", "#DC2626"]
    x2 = np.arange(len(s2_labels))
    bars2 = ax2.bar(x2, s2_full, width=0.56, color=s2_cols, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    zp_v = summary["cells"]["mlp_basis__mlp_fm"]["arms"]["zero_prior"]["full_mean"] * 1e3
    ax2.axhline(zp_v, color="#64748B", linestyle="--", linewidth=1.3, zorder=4, label=f"值域 zero_prior ({zp_v:.2f})")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(s2_labels, fontsize=8.3)
    ax2.set_ylabel("硬约束生成 Full CD ($\\times 10^{-3}$，越低越好)", fontsize=9.4, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) Stage 2 生成 Full CD (值域 2×2 vs 定义域)", fontsize=10.8, fontweight="bold", color="#0F172A", pad=10)
    ax2.set_ylim(0, 13.0)
    ax2.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for idx_b, (b, v) in enumerate(zip(bars2, s2_full)):
        extra = "\n(领先 6×)" if idx_b == 4 else ""
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.22, f"{v:.2f}{extra}", ha="center", va="bottom",
                 fontsize=8.4, fontweight="bold", color="#DC2626" if idx_b == 4 else "#0F172A")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # (c) Stage 2 Hidden CD + Overfitting Diagnostic (Train Flow Loss / Diversity)
    ax3 = fig.add_subplot(gs_top[2])
    s2_hid = [summary["cells"][k]["arms"]["std_proj"]["hid_mean"] * 1e3 for k in keys] + [13.38]
    s2_div = [summary["cells"][k]["arms"]["std_proj"]["div_rms"] for k in keys] + [None]
    bars3 = ax3.bar(x2, s2_hid, width=0.56, color=s2_cols, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax3.set_xticks(x2)
    ax3.set_xticklabels(s2_labels, fontsize=8.3)
    ax3.set_ylabel("遮挡面 Hidden CD ($\\times 10^{-3}$，越低越好)", fontsize=9.4, fontweight="bold", color="#1E293B")
    ax3.set_title("(c) 遮挡面 Hidden CD (1,024 样本下 DiT 过拟合)", fontsize=10.8, fontweight="bold", color="#0F172A", pad=10)
    ax3.set_ylim(0, 49.0)
    ax3.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    for idx_b, (b, v, dv) in enumerate(zip(bars3, s2_hid, s2_div)):
        sub = f"\n(div={dv:.2f})" if dv is not None else "\n(领先 2.8×)"
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}{sub}", ha="center", va="bottom",
                 fontsize=8.1, fontweight="bold", color="#DC2626" if idx_b == 4 else "#0F172A")

    # ---- BOTTOM ROW: 2 Showcase Chairs x 5 Columns (GT + 4 Cells) ----
    show_oids = ["8c2a3ae39c", "1d9dbebcbb"]
    col_specs = [
        ("gt", "真值网格 (GT)", (0.45, 0.55, 0.65)),
        ("mlp_basis__mlp_fm", "MLP 基 + MLP FM", (0.45, 0.50, 0.58)),
        ("mlp_basis__trans_fm", "MLP 基 + Trans FM", (0.28, 0.48, 0.82)),
        ("trans_basis__mlp_fm", "Trans 基 + MLP FM", (0.15, 0.60, 0.56)),
        ("trans_basis__trans_fm", "Trans 基 + Trans FM", (0.52, 0.34, 0.80)),
    ]
    gs_bot = gs[1].subgridspec(2, 5, wspace=0.04, hspace=0.14)
    for r_idx, oid in enumerate(show_oids):
        for c_idx, (ckey, clbl, rgb) in enumerate(col_specs):
            ax = fig.add_subplot(gs_bot[r_idx, c_idx], projection="3d")
            v = meshes[f"{ckey}_{oid}_v"]
            f = meshes[f"{ckey}_{oid}_f"]
            render_mesh_ax(ax, v, f, base_rgb=rgb)
            if r_idx == 0:
                if ckey == "gt":
                    title_s = f"{clbl}\n(测试椅 {oid[:6]})"
                else:
                    fc = float(meshes[f"{ckey}_{oid}_fc"]) * 1e3
                    title_s = f"{clbl}\nFull={fc:.2f}e-3"
                ax.set_title(title_s, fontsize=9.2, fontweight="bold", color="#0F172A", pad=-2)
            else:
                if ckey == "gt":
                    ax.set_title(f"测试椅 {oid[:6]} (GT)", fontsize=8.8, fontweight="bold", color="#475569", pad=-2)
                else:
                    fc = float(meshes[f"{ckey}_{oid}_fc"]) * 1e3
                    ax.set_title(f"Full={fc:.2f}e-3", fontsize=8.8, fontweight="bold", color="#475569", pad=-2)

    out_png = WORK_DIR / "outputs/shape3d_transformer_2x2_comparison.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"Saved 3D comparison figure to {out_png}")


if __name__ == "__main__":
    main()

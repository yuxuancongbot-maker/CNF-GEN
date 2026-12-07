"""Render publication-grade comparison figures for Handle Deformation final matrix."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def _shaded_colors(
    verts: np.ndarray,
    faces: np.ndarray,
    base_rgb: tuple[float, float, float] = (0.72, 0.78, 0.86),
    per_face_scalar: np.ndarray | None = None,
    vmax: float = 0.08,
) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, norms, out=np.zeros_like(n), where=norms > 1e-12)
    light = np.array([0.45, 0.55, 0.70])
    light = light / np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.clip(np.abs(n @ light), 0.0, 1.0)

    if per_face_scalar is None:
        rgb = np.outer(shade, np.array(base_rgb))
    else:
        cmap = plt.get_cmap("turbo")
        t = np.clip(per_face_scalar / max(vmax, 1e-8), 0.0, 1.0)
        raw_rgb = cmap(t)[:, :3]
        rgb = raw_rgb * (0.45 + 0.55 * shade[:, None])
    return np.clip(rgb, 0.0, 1.0)


def _draw_mesh(
    ax: plt.Axes,
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    title: str,
    handles: np.ndarray | None = None,
    extra_handles: np.ndarray | None = None,
    base_rgb: tuple[float, float, float] = (0.72, 0.78, 0.86),
    per_vertex_scalar: np.ndarray | None = None,
    vmax: float = 0.08,
    lim: float = 0.0,
    elev: float = 18.0,
    azim: float = -55.0,
) -> None:
    # Map (x, z, y) so Y-up DT4D animals stand upright in Matplotlib's Z-up 3D axes
    v_plot = verts[:, [0, 2, 1]]
    tris = v_plot[faces]
    face_scalar = None
    if per_vertex_scalar is not None:
        face_scalar = per_vertex_scalar[faces].mean(axis=1)
    colors = _shaded_colors(
        v_plot, faces, base_rgb=base_rgb, per_face_scalar=face_scalar, vmax=vmax
    )
    poly = Poly3DCollection(tris, facecolors=colors, edgecolors="none", antialiaseds=False)
    ax.add_collection3d(poly)
    if handles is not None:
        hp = v_plot[handles]
        ax.scatter(hp[:, 0], hp[:, 1], hp[:, 2], c="#d62728", s=16, depthshade=False, zorder=10)
    if extra_handles is not None:
        ep = v_plot[extra_handles]
        ax.scatter(
            ep[:, 0],
            ep[:, 1],
            ep[:, 2],
            c="#ff7f0e",
            edgecolors="black",
            linewidths=0.6,
            s=36,
            depthshade=False,
            zorder=11,
        )
    span = float(np.max(v_plot.max(axis=0) - v_plot.min(axis=0)))
    half = max(0.28, 0.48 * span) if lim <= 0 else lim
    c = 0.5 * (v_plot.max(axis=0) + v_plot.min(axis=0))
    ax.set_xlim(c[0] - half, c[0] + half)
    ax.set_ylim(c[1] - half, c[1] + half)
    ax.set_zlim(c[2] - half, c[2] + half)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(title, fontsize=9.5, pad=2)


def render_fig1_diversity(run_dir: Path, fig_dir: Path) -> Path:
    npz_files = sorted((run_dir / "tier1_samples").glob("*.npz"))
    fig = plt.figure(figsize=(15.5, 3.3 * len(npz_files)), dpi=220)
    for row, p in enumerate(npz_files):
        ident = p.stem.split("_")[0]
        d = np.load(p)
        src = d["source_norm"]
        faces = d["faces"]
        h_idx = d["handle_indices"]
        gt = d["gt_disp_norm"]
        harm = d["r1_harmonic"][0]
        biharm = d["r1_cnf_biharm"]

        # Pick the pair with largest pairwise displacement RMSE for clear visual contrast
        best_pair = (0, 1)
        best_rmse = -1.0
        for i, j in combinations(range(len(biharm)), 2):
            rm = float(np.sqrt(np.mean(np.sum((biharm[i] - biharm[j]) ** 2, axis=-1))))
            if rm > best_rmse:
                best_rmse = rm
                best_pair = (i, j)
        i_a, i_b = best_pair
        diff_mag = np.linalg.norm(biharm[i_a] - biharm[i_b], axis=-1)

        panels = [
            (src, f"{ident}: Source + 15 Handles", (0.76, 0.78, 0.80), None, h_idx),
            (src + gt, f"{ident}: GT Target", (0.68, 0.82, 0.74), None, h_idx),
            (src + harm, "Harmonic (Single)", (0.84, 0.76, 0.70), None, h_idx),
            (src + biharm[i_a], f"CNF-Biharm Sample #{i_a}", (0.68, 0.77, 0.88), None, h_idx),
            (
                src + biharm[i_b],
                f"CNF-Biharm #{i_b} (Δ={best_rmse:.3f})",
                (0.68, 0.77, 0.88),
                diff_mag,
                h_idx,
            ),
        ]
        vmax_row = max(0.03, float(np.percentile(diff_mag, 98)))
        for col, (v, title, rgb, scal, h) in enumerate(panels):
            ax = fig.add_subplot(len(npz_files), 5, row * 5 + col + 1, projection="3d")
            _draw_mesh(
                ax,
                v,
                faces,
                title=title,
                handles=h,
                base_rgb=rgb,
                per_vertex_scalar=scal,
                vmax=vmax_row,
            )
            if col == 4:
                sm = plt.cm.ScalarMappable(
                    cmap=plt.get_cmap("turbo"),
                    norm=plt.Normalize(vmin=0.0, vmax=vmax_row),
                )
                sm.set_array([])
                cbar = fig.colorbar(sm, ax=ax, fraction=0.032, pad=0.01, shrink=0.65)
                cbar.ax.tick_params(labelsize=7.5)
                cbar.set_label("|Δu| (bbox)", fontsize=7.5)

    fig.suptitle(
        "Tier-1 Strictly Unseen Identities: Diverse Valid Deformations Under Exact 15-Handle CNF",
        fontsize=12,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out = fig_dir / "fig01_tier1_diversity_showcase.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def render_fig2_interactive_edit(run_dir: Path, fig_dir: Path) -> Path:
    npz_files = sorted((run_dir / "tier1_samples").glob("*.npz"))
    fig = plt.figure(figsize=(13.5, 3.4 * len(npz_files)), dpi=220)
    for row, p in enumerate(npz_files):
        ident = p.stem.split("_")[0]
        d = np.load(p)
        src = d["source_norm"]
        faces = d["faces"]
        h15 = d["handle_indices"]
        extra5 = d["extra5_indices"]
        gt = d["gt_disp_norm"]
        raw0 = d["r1_raw"][0]
        cf0 = d["r2_clamp_final_20"][0]
        cb0 = d["r2_cnf_biharm_20"][0]

        err_raw = np.linalg.norm(raw0 - gt, axis=-1)
        err_cf = np.linalg.norm(cf0 - gt, axis=-1)
        err_cb = np.linalg.norm(cb0 - gt, axis=-1)
        vmax = max(0.05, float(np.percentile(err_raw, 96)))

        panels = [
            (src + gt, f"{ident}: GT Target (+5 Orange Pins)", None),
            (src + raw0, "Raw 15h (Misses +5 Pins)", err_raw),
            (src + cf0, "Clamp-Final 20h (Local Spikes)", err_cf),
            (src + cb0, "CNF-Biharm 20h (Smooth + Exact)", err_cb),
        ]
        for col, (v, title, scal) in enumerate(panels):
            ax = fig.add_subplot(len(npz_files), 4, row * 4 + col + 1, projection="3d")
            _draw_mesh(
                ax,
                v,
                faces,
                title=title,
                handles=h15,
                extra_handles=extra5,
                base_rgb=(0.70, 0.82, 0.74),
                per_vertex_scalar=scal,
                vmax=vmax,
            )
            if col == 3:
                sm = plt.cm.ScalarMappable(
                    cmap=plt.get_cmap("turbo"),
                    norm=plt.Normalize(vmin=0.0, vmax=vmax),
                )
                sm.set_array([])
                cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.01, shrink=0.65)
                cbar.ax.tick_params(labelsize=7.5)
                cbar.set_label("|u-u_GT| (bbox)", fontsize=7.5)

    fig.suptitle(
        "Regime 2a: Test-Time Interactive +5 Extra-Pin Editing (Color = Pointwise Error to GT)",
        fontsize=12,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out = fig_dir / "fig02_regime2a_interactive_edit.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def render_fig3_quantitative(run_dir: Path, fig_dir: Path) -> Path:
    data = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    all_arms = data["regime1_summary"]["all_8_identities"]["arms"]
    arm_order = [
        "Harmonic",
        "Raw",
        "Clamp-Final",
        "Clamp-Path",
        "CNF-Gauss",
        "CNF-Mat52",
        "CNF-Biharm",
    ]
    colors = ["#8c8c8c", "#d62728", "#ff7f0e", "#9467bd", "#1f77b4", "#17becf", "#2ca02c"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=220)

    # Panel A: Handle Max Error (log scale, floor at 1e-19 for display)
    ax = axes[0]
    vals = [max(all_arms[a]["handle_max_err"], 1e-19) for a in arm_order]
    ax.bar(range(len(arm_order)), vals, color=colors)
    ax.axhline(1e-5, color="black", linestyle="--", linewidth=1.0, label="Gate 1e-5")
    ax.set_yscale("log")
    ax.set_ylim(1e-20, 1e-1)
    ax.set_xticks(range(len(arm_order)))
    ax.set_xticklabels(arm_order, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("Max Handle Error (norm. bbox)")
    ax.set_title("(a) Handle Constraint Precision (16 conds)")
    ax.legend(fontsize=8, loc="upper right")

    # Panel B: Whole-Mesh Free-Surface RMSE
    ax = axes[1]
    rmses = [all_arms[a]["free_rmse_mean"] for a in arm_order]
    ax.bar(range(len(arm_order)), rmses, color=colors)
    ax.set_xticks(range(len(arm_order)))
    ax.set_xticklabels(arm_order, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean Free-Surface RMSE ↓")
    ax.set_title("(b) Whole-Mesh Recovery Quality (8 IDs)")
    ymin = min(rmses) * 0.85
    ymax = max(rmses) * 1.08
    ax.set_ylim(ymin, ymax)

    # Panel C: Regime 2a Interactive +5 Pin Extra-Pin 1-Ring Edge Distortion
    ax = axes[2]
    r2_names = [
        "Raw(15h)",
        "Clamp-Final(20h)",
        "CNF-Gauss(20h)",
        "CNF-Mat52(20h)",
        "CNF-Biharm(20h)",
    ]
    r2_cols = ["#d62728", "#ff7f0e", "#1f77b4", "#17becf", "#2ca02c"]
    r2_list = data["regime2_tier1_large"]
    e1_means = [
        float(
            np.mean(
                [r["regime2a_interactive_edit"][n]["extra5_1ring_edge_gt_p95_med"] for r in r2_list]
            )
        )
        for n in r2_names
    ]
    ax.bar(range(len(r2_names)), e1_means, color=r2_cols, alpha=0.85)
    markers = ["o", "s", "^"]
    for idx_r, r in enumerate(r2_list):
        pts_y = [
            r["regime2a_interactive_edit"][n]["extra5_1ring_edge_gt_p95_med"] for n in r2_names
        ]
        ax.scatter(
            range(len(r2_names)),
            pts_y,
            color="black",
            marker=markers[idx_r % len(markers)],
            s=28,
            zorder=5,
            label=r["identity"],
        )
    ax.legend(fontsize=7.5, loc="upper right", frameon=True)
    ax.set_xticks(range(len(r2_names)))
    ax.set_xticklabels(
        ["Raw", "Clamp-Final", "CNF-Gauss", "CNF-Mat52", "CNF-Biharm"],
        rotation=25,
        ha="right",
        fontsize=8.5,
    )
    ax.set_ylabel("Extra-Pin 1-Ring Edge Distortion P95 ↓")
    ax.set_title("(c) Regime 2a: +5 Interactive Pins Smoothness")

    fig.tight_layout()
    out = fig_dir / "fig03_quality_tradeoff_summary.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Handle Deformation figures.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs/final_matrix",
    )
    args = parser.parse_args()
    fig_dir = args.run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    f1 = render_fig1_diversity(args.run_dir, fig_dir)
    f2 = render_fig2_interactive_edit(args.run_dir, fig_dir)
    f3 = render_fig3_quantitative(args.run_dir, fig_dir)
    print("Rendered figures:", f1.name, f2.name, f3.name)


if __name__ == "__main__":
    main()

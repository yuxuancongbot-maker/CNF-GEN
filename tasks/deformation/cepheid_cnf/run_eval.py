"""Evaluation entrypoint for handle deformation with Cepheid + CNF.

Regime 1: 8 DT4D identities (3 Tier-1 unseen + 5 Tier-2 flow-unseen) x 2 motion amplitudes
(p50, p90) x 7 paired arms x 8 stochastic samples.
Regime 2: Test-time +5 interactive handle editing (2a) and barycentric / directional-Jacobian
constraints (2b) on Tier-1 large-motion conditions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
MOD_DIR = Path(__file__).resolve().parent
for p in (str(MOD_DIR), str(ROOT / "experiments/learned_basis_hybrid_cnf/src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from cepheid_adapter import CepheidPriorAdapter  # noqa: E402
from cnf_core import (  # noqa: E402
    build_intrinsic_biharmonic_basis,
    evaluate_barycentric,
    gaussian_rbf_matrix,
    matern52_kernel_grad_x,
    matern52_kernel_matrix,
    project_barycentric_handles_batch,
    project_vertex_handles_batch,
    solve_value_and_jacobian_matern52,
)
from dt4d_prep import (  # noqa: E402
    contract_mesh_and_select_handles,
    deterministic_fps,
    load_anime_mesh_and_frames,
    select_moderate_and_large_frames,
    sha256_file,
)
from metrics import (  # noqa: E402
    build_interior_edge_face_pairs,
    evaluate_arm_metrics,
    paired_bootstrap_ci,
)

# Frozen clip bindings: Tier-1 (strictly unseen by Cepheid network & amplitude rule)
# and Tier-2 (Cepheid DT4D test_identities; flow-unseen, scalar rule source exposure only).
FROZEN_CLIPS: list[dict[str, str]] = [
    {
        "tier": "tier1_strict_unseen",
        "id": "bear9AK",
        "rel": "animals/bear9AK_Agression/bear9AK_Agression.anime",
    },
    {
        "tier": "tier1_strict_unseen",
        "id": "doggieMN5",
        "rel": "animals/doggieMN5_Agression/doggieMN5_Agression.anime",
    },
    {
        "tier": "tier1_strict_unseen",
        "id": "hogRD",
        "rel": "animals/hogRD_Sleep0/hogRD_Sleep0.anime",
    },
    {
        "tier": "tier2_flow_unseen",
        "id": "elkML",
        "rel": "animals/elkML_Actions0/elkML_Actions0.anime",
    },
    {"tier": "tier2_flow_unseen", "id": "foxYSY", "rel": "animals/foxYSY_Lie/foxYSY_Lie.anime"},
    {
        "tier": "tier2_flow_unseen",
        "id": "tigerD8H",
        "rel": "animals/tigerD8H_Sleep6/tigerD8H_Sleep6.anime",
    },
    {
        "tier": "tier2_flow_unseen",
        "id": "raccoonVGG",
        "rel": "animals/raccoonVGG_Idle6/raccoonVGG_Idle6.anime",
    },
    {
        "tier": "tier2_flow_unseen",
        "id": "moose45D",
        "rel": "animals/moose45D_hide/moose45D_hide.anime",
    },
]


def _sha_text_lf(path: Path) -> str:
    """Line-ending-normalized SHA-256 for text files."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run_regime1_condition(
    adapter: CepheidPriorAdapter,
    prep_mesh: dict[str, Any],
    face_pairs: np.ndarray,
    gt_disp_raw: np.ndarray,
    *,
    n_samples: int = 8,
    n_steps: int = 30,
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    src = prep_mesh["source"]
    src_norm = prep_mesh["source_norm"]
    bbox_diag = prep_mesh["bbox_diag"]
    faces = prep_mesh["faces"]
    edges = prep_mesh["edges"]
    h_idx = prep_mesh["handle_indices"]

    gt_disp_norm = gt_disp_raw / bbox_diag
    obs_disp_raw = gt_disp_raw[h_idx]
    obs_disp_norm = gt_disp_norm[h_idx]

    arms, sample_meta = adapter.sample_paired_arms(
        src,
        faces,
        h_idx,
        obs_disp_raw,
        bbox_diag,
        n_samples=n_samples,
        n_steps=n_steps,
        seed=seed,
    )
    raw = arms["Raw"]

    # Build 3 CNF bases and solve via existing FP64 hard_project_H
    t0 = time.perf_counter()
    phi_gauss = gaussian_rbf_matrix(src_norm, src_norm[h_idx], 0.1)
    cnf_gauss, info_gauss = project_vertex_handles_batch(phi_gauss, raw, h_idx, obs_disp_norm)
    t_gauss = time.perf_counter() - t0

    t0 = time.perf_counter()
    phi_mat52 = matern52_kernel_matrix(src_norm, src_norm[h_idx], 0.25)
    cnf_mat52, info_mat52 = project_vertex_handles_batch(phi_mat52, raw, h_idx, obs_disp_norm)
    t_mat52 = time.perf_counter() - t0

    t0 = time.perf_counter()
    phi_biharm = build_intrinsic_biharmonic_basis(len(src_norm), edges, h_idx, alpha=8.0)
    cnf_biharm, info_biharm = project_vertex_handles_batch(phi_biharm, raw, h_idx, obs_disp_norm)
    t_biharm = time.perf_counter() - t0

    arms["CNF-Gauss"] = cnf_gauss
    arms["CNF-Mat52"] = cnf_mat52
    arms["CNF-Biharm"] = cnf_biharm

    metrics_by_arm: dict[str, Any] = {}
    for name, arr in arms.items():
        metrics_by_arm[name] = evaluate_arm_metrics(
            src_norm,
            faces,
            edges,
            h_idx,
            obs_disp_norm,
            gt_disp_norm,
            arr,
            face_pairs=face_pairs,
            compute_crossings=True,
        )

    cond_report = {
        "sampling_meta": sample_meta,
        "cnf_timings_sec": {
            "CNF-Gauss": t_gauss,
            "CNF-Mat52": t_mat52,
            "CNF-Biharm": t_biharm,
        },
        "cnf_solver_cond": {
            "CNF-Gauss": info_gauss["cond_H"],
            "CNF-Mat52": info_mat52["cond_H"],
            "CNF-Biharm": info_biharm["cond_H"],
        },
        "arms": metrics_by_arm,
    }
    return cond_report, arms


def run_regime2_interactive_and_continuous(
    adapter: CepheidPriorAdapter,
    prep_mesh: dict[str, Any],
    face_pairs: np.ndarray,
    gt_disp_raw: np.ndarray,
    raw_15: np.ndarray,
    *,
    n_samples: int = 8,
    n_steps: int = 30,
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Regime 2a: Test-time interactive extra-pin editing (5 unseen pins added to 15 handles).
    Regime 2b: Continuous off-vertex barycentric handles + joint value/Jacobian constraints.
    """
    src_norm = prep_mesh["source_norm"]
    bbox_diag = prep_mesh["bbox_diag"]
    faces = prep_mesh["faces"]
    edges = prep_mesh["edges"]
    h15 = prep_mesh["handle_indices"]
    main_v = prep_mesh["main_component_vertices"]
    gt_norm = gt_disp_raw / bbox_diag

    # Pick 5 deterministic unseen extra pins on main connected component (far from h15)
    cand_pool = np.setdiff1d(main_v, h15)
    # Pick farthest 5 from existing h15
    d_to_h15 = np.min(
        np.linalg.norm(src_norm[cand_pool, None, :] - src_norm[None, h15, :], axis=-1), axis=1
    )
    extra_idx_list: list[int] = []
    min_d = d_to_h15.copy()
    for _ in range(5):
        pick_pos = int(np.argmax(min_d))
        v_id = int(cand_pool[pick_pos])
        extra_idx_list.append(v_id)
        d_new = np.linalg.norm(src_norm[cand_pool] - src_norm[v_id], axis=-1)
        min_d = np.minimum(min_d, d_new)
    extra5 = np.sort(np.asarray(extra_idx_list, dtype=np.int64))
    h20 = np.sort(np.concatenate([h15, extra5]))
    tgt20 = gt_norm[h20]

    # Pointwise overwrite baseline on all 20 handles
    t0 = time.perf_counter()
    clamp_final_20 = raw_15.copy()
    clamp_final_20[:, h20, :] = tgt20[None]
    t_cf20 = time.perf_counter() - t0

    t0 = time.perf_counter()
    phi_g20 = gaussian_rbf_matrix(src_norm, src_norm[h20], 0.1)
    cnf_g20, _ = project_vertex_handles_batch(phi_g20, raw_15, h20, tgt20)
    t_g20 = time.perf_counter() - t0

    t0 = time.perf_counter()
    phi_m20 = matern52_kernel_matrix(src_norm, src_norm[h20], 0.25)
    cnf_m20, _ = project_vertex_handles_batch(phi_m20, raw_15, h20, tgt20)
    t_m20 = time.perf_counter() - t0

    t0 = time.perf_counter()
    phi_b20 = build_intrinsic_biharmonic_basis(len(src_norm), edges, h20, alpha=8.0)
    cnf_b20, _ = project_vertex_handles_batch(phi_b20, raw_15, h20, tgt20)
    t_b20 = time.perf_counter() - t0

    # Full prior re-inference with Clamp-Path on all 20 handles
    arms20_rerun, meta20_rerun = adapter.sample_paired_arms(
        prep_mesh["source"],
        faces,
        h20,
        gt_disp_raw[h20],
        bbox_diag,
        n_samples=n_samples,
        n_steps=n_steps,
        seed=seed,
    )
    rerun_cp20 = arms20_rerun["Clamp-Path"]

    edit_timings = {
        "Raw(15h)": 0.0,
        "Clamp-Final(20h)": t_cf20,
        "CNF-Gauss(20h)": t_g20,
        "CNF-Mat52(20h)": t_m20,
        "CNF-Biharm(20h)": t_b20,
        "Rerun-Clamp-Path(20h)": meta20_rerun["timings_sec"]["Clamp-Path"],
    }

    edit_arms = {
        "Raw(15h)": raw_15,
        "Clamp-Final(20h)": clamp_final_20,
        "CNF-Gauss(20h)": cnf_g20,
        "CNF-Mat52(20h)": cnf_m20,
        "CNF-Biharm(20h)": cnf_b20,
        "Rerun-Clamp-Path(20h)": rerun_cp20,
    }
    edit_metrics: dict[str, Any] = {}
    for name, arr in edit_arms.items():
        # Evaluate with extra5 as the focused 1-ring handles AND h20 for full handle accuracy
        m_all = evaluate_arm_metrics(
            src_norm,
            faces,
            edges,
            h20,
            tgt20,
            gt_norm,
            arr,
            face_pairs=face_pairs,
            compute_crossings=True,
        )
        m_extra = evaluate_arm_metrics(
            src_norm,
            faces,
            edges,
            extra5,
            gt_norm[extra5],
            gt_norm,
            arr,
            face_pairs=face_pairs,
            compute_crossings=False,
        )
        m_all["extra5_handle_max_err"] = m_extra["handle_max_err"]
        m_all["extra5_1ring_edge_gt_p95_med"] = m_extra["onering_edge_gt_p95_med"]
        m_all["extra5_1ring_area_gt_p95_med"] = m_extra["onering_area_gt_p95_med"]
        m_all["edit_time_sec"] = float(edit_timings[name])
        if name == "Rerun-Clamp-Path(20h)":
            m_all["rerun_time_sec"] = float(edit_timings[name])
        edit_metrics[name] = m_all

    # Regime 2b-1: Continuous off-vertex barycentric surface-interior handles (5 interior points)
    # Pick 5 triangles whose vertices are in main_v
    in_main = np.zeros(len(src_norm), dtype=bool)
    in_main[main_v] = True
    main_faces = np.flatnonzero(in_main[faces[:, 0]] & in_main[faces[:, 1]] & in_main[faces[:, 2]])
    step = max(1, len(main_faces) // 5)
    bary_f_idx = main_faces[::step][:5]
    bary_w = np.full((len(bary_f_idx), 3), 1.0 / 3.0, dtype=np.float64)
    tgt_bary = evaluate_barycentric(gt_norm, faces, bary_f_idx, bary_w)
    raw_bary = evaluate_barycentric(raw_15, faces, bary_f_idx, bary_w)
    raw_bary_err = float(np.linalg.norm(raw_bary - tgt_bary[None], axis=-1).max())

    bary_anchor_v = np.unique(faces[bary_f_idx].ravel())
    phi_bary = build_intrinsic_biharmonic_basis(len(src_norm), edges, bary_anchor_v, alpha=8.0)
    corr_bary, info_bary = project_barycentric_handles_batch(
        src_norm, faces, raw_15, bary_f_idx, bary_w, tgt_bary, basis_all_override=phi_bary
    )
    pred_bary = evaluate_barycentric(corr_bary, faces, bary_f_idx, bary_w)
    cnf_bary_err = float(np.linalg.norm(pred_bary - tgt_bary[None], axis=-1).max())

    # Regime 2b-2: Joint 15 vertex handles + 3 local directional Jacobian constraints (C^2 Matern)
    centers_40 = src_norm[main_v[deterministic_fps(src_norm[main_v], 40, seed=1)]]
    # Ensure h15 are included in centers for well-conditioned value rows
    centers = np.vstack([src_norm[h15], centers_40])
    # Deduplicate close centers
    uniq_c = [centers[0]]
    for pt in centers[1:]:
        if np.min(np.linalg.norm(np.asarray(uniq_c) - pt, axis=-1)) > 1e-3:
            uniq_c.append(pt)
    centers = np.asarray(uniq_c, dtype=np.float64)

    jac_pts = src_norm[h15[:3]]
    jac_dirs = np.eye(3, dtype=np.float64)  # x, y, z unit directions at first 3 handles
    # Estimate local directional derivative from nearest neighbor difference on GT vs Raw
    raw_jac = np.zeros((3, 3), dtype=np.float64)
    tgt_jac = np.zeros((3, 3), dtype=np.float64)
    for j in range(3):
        vi = int(h15[j])
        nbrs = np.unique(np.concatenate([edges[edges[:, 0] == vi, 1], edges[edges[:, 1] == vi, 0]]))
        dx = src_norm[nbrs] - src_norm[vi]
        du_gt = gt_norm[nbrs] - gt_norm[vi]
        du_raw = raw_15[0, nbrs] - raw_15[0, vi]
        # Least-squares local 3x3 Jacobian estimate on 1-ring
        J_gt, _, _, _ = np.linalg.lstsq(dx, du_gt, rcond=None)  # [3, 3] (dx @ J = du)
        J_raw, _, _, _ = np.linalg.lstsq(dx, du_raw, rcond=None)
        tgt_jac[j] = jac_dirs[j] @ J_gt
        raw_jac[j] = jac_dirs[j] @ J_raw

    corr_jac, coeffs_jac, info_jac = solve_value_and_jacobian_matern52(
        src_norm,
        raw_15[0],
        h15,
        gt_norm[h15],
        jac_pts,
        jac_dirs,
        raw_jac,
        tgt_jac,
        basis_centers=centers,
        ell=0.25,
    )
    jac_val_err = float(np.linalg.norm(corr_jac[h15] - gt_norm[h15], axis=-1).max())
    grad_q = matern52_kernel_grad_x(jac_pts, centers, 0.25).numpy()
    pred_jac_delta = np.einsum("jd,jdk,ck->jc", jac_dirs, grad_q, coeffs_jac)
    jac_deriv_err = float(np.linalg.norm(pred_jac_delta - (tgt_jac - raw_jac), axis=-1).max())
    raw_jac_err = float(np.linalg.norm(raw_jac - tgt_jac, axis=-1).max())

    report = {
        "extra5_indices": extra5.tolist(),
        "regime2a_interactive_edit": edit_metrics,
        "regime2b_continuous_barycentric": {
            "n_interior_handles": len(bary_f_idx),
            "raw_max_err": raw_bary_err,
            "cnf_biharm_max_err": cnf_bary_err,
            "cond_H": info_bary["cond_H"],
        },
        "regime2b_local_jacobian": {
            "n_value_handles": len(h15),
            "n_jacobian_dirs": 3,
            "raw_jacobian_max_err": raw_jac_err,
            "cnf_matern52_val_max_err": jac_val_err,
            "cnf_matern52_jac_max_err": jac_deriv_err,
            "cond_H": info_jac["cond_H"],
        },
    }
    return report, edit_arms


def summarize_regime1(conditions: list[dict[str, Any]], tier_filter: str | None = None) -> dict:
    sub = [c for c in conditions if tier_filter is None or c["tier"] == tier_filter]
    arm_names = list(sub[0]["regime1"]["arms"].keys())
    summary: dict[str, Any] = {"n_conditions": len(sub), "arms": {}, "bootstrap_vs_raw": {}}

    for name in arm_names:
        h_max = max(c["regime1"]["arms"][name]["handle_max_err"] for c in sub)
        h_pass = sum(c["regime1"]["arms"][name]["handle_pass_count"] for c in sub)
        h_tot = sum(c["regime1"]["arms"][name]["n_samples"] for c in sub)
        summary["arms"][name] = {
            "handle_max_err": float(h_max),
            "handle_pass_rate": f"{h_pass}/{h_tot}",
            "free_rmse_mean": float(
                np.mean([c["regime1"]["arms"][name]["free_rmse_med"] for c in sub])
            ),
            "edge_gt_p95_mean": float(
                np.mean([c["regime1"]["arms"][name]["edge_gt_p95_med"] for c in sub])
            ),
            "area_gt_p95_mean": float(
                np.mean([c["regime1"]["arms"][name]["area_gt_p95_med"] for c in sub])
            ),
            "onering_edge_gt_p95_mean": float(
                np.mean([c["regime1"]["arms"][name]["onering_edge_gt_p95_med"] for c in sub])
            ),
            "onering_area_gt_p95_mean": float(
                np.mean([c["regime1"]["arms"][name]["onering_area_gt_p95_med"] for c in sub])
            ),
            "dihedral_mae_deg_mean": float(
                np.mean([c["regime1"]["arms"][name]["dihedral_mae_deg_med"] for c in sub])
            ),
            "normal_flips_mean": float(
                np.mean([c["regime1"]["arms"][name]["normal_flips_med"] for c in sub])
            ),
            "degen_total": int(sum(c["regime1"]["arms"][name]["degen_total"] for c in sub)),
            "crossings_total": int(sum(c["regime1"]["arms"][name]["crossings_total"] for c in sub)),
            "valid_pair_count_total": int(
                sum(c["regime1"]["arms"][name]["valid_pair_count"] for c in sub)
            ),
            "valid_pair_rmse_mean": float(
                np.mean([c["regime1"]["arms"][name]["valid_pair_rmse_med"] for c in sub])
            ),
        }

    # Identity-clustered paired bootstrap (averaging frames per identity first).
    id_order = sorted({c["identity"] for c in sub})
    by_id: dict[str, list[dict[str, Any]]] = {ident: [] for ident in id_order}
    for c in sub:
        by_id[c["identity"]].append(c)

    summary["n_identities"] = len(id_order)
    summary["bootstrap_unit"] = "identity_cluster"

    for metric_key in [
        "free_rmse_med",
        "edge_gt_p95_med",
        "onering_area_gt_p95_med",
        "dihedral_mae_deg_med",
        "crossings_total",
    ]:
        a_vals = np.array(
            [
                float(np.mean([c["regime1"]["arms"]["CNF-Biharm"][metric_key] for c in by_id[i]]))
                for i in id_order
            ]
        )
        comp: dict[str, Any] = {}
        for ref in ["CNF-Gauss", "CNF-Mat52", "Clamp-Path", "Clamp-Final", "Raw"]:
            b_vals = np.array(
                [
                    float(np.mean([c["regime1"]["arms"][ref][metric_key] for c in by_id[i]]))
                    for i in id_order
                ]
            )
            comp[f"CNF-Biharm_vs_{ref}"] = paired_bootstrap_ci(a_vals, b_vals)
        summary["bootstrap_vs_raw"][metric_key] = comp
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen Handle Deformation final matrix.")
    ext_root = ROOT.parent / "_external"
    parser.add_argument(
        "--d4d-root",
        type=Path,
        default=Path(os.environ.get("CNF_D4D_ROOT", str(ROOT.parent / "DeformingThings4D"))),
    )
    parser.add_argument(
        "--cepheid-src",
        type=Path,
        default=Path(
            os.environ.get(
                "CEPHEID_SOURCE_ROOT",
                str(ext_root / "cepheid-30a61136eb99e5bffdc853fad69b682eb1f2b640"),
            )
        ),
    )
    parser.add_argument(
        "--cepheid-weights",
        type=Path,
        default=Path(
            os.environ.get(
                "CEPHEID_WEIGHTS_ROOT",
                str(ext_root / "cepheid-weights-dd79f42a526f3d57252b271895aaeb34351f33b5"),
            )
        ),
    )
    parser.add_argument(
        "--cepheid-overlay",
        type=Path,
        default=Path(
            os.environ.get(
                "CEPHEID_OVERLAY_ROOT",
                str(ext_root / "cepheid-cpu-overlay-safetensors-0.5.3"),
            )
        ),
    )
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--n-samples", type=int, default=8)
    parser.add_argument("--n-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=MOD_DIR / "outputs/final_matrix",
    )
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "tier1_samples"
    cache_dir.mkdir(parents=True, exist_ok=True)

    t_global = time.perf_counter()
    adapter = CepheidPriorAdapter(
        args.cepheid_weights,
        args.cepheid_src,
        overlay_root=args.cepheid_overlay,
        device=args.device,
        verify=False,
    )
    print(f"Loaded Cepheid on {args.device} in {adapter.load_seconds:.2f}s", flush=True)

    conditions: list[dict[str, Any]] = []
    regime2_results: list[dict[str, Any]] = []

    for clip in FROZEN_CLIPS:
        ident = clip["id"]
        tier = clip["tier"]
        anime_path = (args.d4d_root / clip["rel"]).resolve(strict=True)
        clip_sha = sha256_file(anime_path)
        raw_verts, raw_faces, _ = load_anime_mesh_and_frames(anime_path, frame_numbers=[1])
        prep_mesh = contract_mesh_and_select_handles(
            raw_verts, raw_faces, n_keep=3000, n_handles=15, seed=args.seed
        )
        face_pairs = build_interior_edge_face_pairs(prep_mesh["faces"])
        f_mod, f_lrg, frame_info = select_moderate_and_large_frames(
            anime_path, prep_mesh["kept_indices"], prep_mesh["bbox_diag"]
        )
        _, _, frame_offsets = load_anime_mesh_and_frames(
            anime_path, frame_numbers=[f_mod, f_lrg], require_finite=True
        )
        comp = prep_mesh["component_info"]
        print(
            f"\n[{tier}] {ident}: main_comp={comp['main_component_vertices']}/3000, "
            f"isolated={comp['isolated_vertices']}, "
            f"frames=({f_mod}[{frame_info['moderate_rms']:.3f}], "
            f"{f_lrg}[{frame_info['large_rms']:.3f}])",
            flush=True,
        )

        for label, f_num in [("moderate", f_mod), ("large", f_lrg)]:
            gt_disp = frame_offsets[f_num][prep_mesh["kept_indices"]]
            t_c = time.perf_counter()
            r1_report, r1_arms = run_regime1_condition(
                adapter,
                prep_mesh,
                face_pairs,
                gt_disp,
                n_samples=args.n_samples,
                n_steps=args.n_steps,
                seed=args.seed,
            )
            dt = time.perf_counter() - t_c
            b = r1_report["arms"]["CNF-Biharm"]
            cp = r1_report["arms"]["Clamp-Path"]
            g = r1_report["arms"]["CNF-Gauss"]
            print(
                f"  {ident} {label:8s} (f{f_num:3d}) [{dt:5.1f}s] | "
                f"RMSE P={cp['free_rmse_med']:.5f} G={g['free_rmse_med']:.5f} "
                f"B={b['free_rmse_med']:.5f} | "
                f"Cross P={cp['crossings_total']:3d} G={g['crossings_total']:3d} "
                f"B={b['crossings_total']:3d} | ValidDiv={b['valid_pair_rmse_med']:.4f}",
                flush=True,
            )
            conditions.append(
                {
                    "tier": tier,
                    "identity": ident,
                    "clip_rel": clip["rel"],
                    "clip_sha256": clip_sha,
                    "amplitude_label": label,
                    "frame": f_num,
                    "component_info": prep_mesh["component_info"],
                    "frame_selection": frame_info,
                    "regime1": r1_report,
                }
            )

            # Save Tier-1 large-motion samples & run Regime 2 on Tier-1 large-motion
            if tier == "tier1_strict_unseen" and label == "large":
                r2_report, r2_arms = run_regime2_interactive_and_continuous(
                    adapter,
                    prep_mesh,
                    face_pairs,
                    gt_disp,
                    r1_arms["Raw"],
                    n_samples=args.n_samples,
                    n_steps=args.n_steps,
                    seed=args.seed,
                )
                regime2_results.append(
                    {
                        "identity": ident,
                        "frame": f_num,
                        "clip_rel": clip["rel"],
                        **r2_report,
                    }
                )
                cf20 = r2_report["regime2a_interactive_edit"]["Clamp-Final(20h)"]
                cb20 = r2_report["regime2a_interactive_edit"]["CNF-Biharm(20h)"]
                e_cf = cf20["extra5_1ring_edge_gt_p95_med"]
                e_cb = cb20["extra5_1ring_edge_gt_p95_med"]
                bary_e = r2_report["regime2b_continuous_barycentric"]["cnf_biharm_max_err"]
                jac_e = r2_report["regime2b_local_jacobian"]["cnf_matern52_jac_max_err"]
                print(
                    f"    [Regime 2a +5 pins] Clamp-Final -> CNF-Biharm: "
                    f"RMSE {cf20['free_rmse_med']:.5f}->{cb20['free_rmse_med']:.5f}, "
                    f"1R-Edge {e_cf:.3f}->{e_cb:.3f}, "
                    f"Cross {cf20['crossings_total']}->{cb20['crossings_total']} | "
                    f"[2b Bary={bary_e:.2e}, Jac={jac_e:.2e}]",
                    flush=True,
                )
                # Save compact NPZ for visual rendering
                np.savez_compressed(
                    cache_dir / f"{ident}_f{f_num}_large.npz",
                    source_norm=prep_mesh["source_norm"],
                    faces=prep_mesh["faces"],
                    handle_indices=prep_mesh["handle_indices"],
                    extra5_indices=np.asarray(r2_report["extra5_indices"], dtype=np.int64),
                    gt_disp_norm=gt_disp / prep_mesh["bbox_diag"],
                    r1_harmonic=r1_arms["Harmonic"],
                    r1_raw=r1_arms["Raw"],
                    r1_clamp_path=r1_arms["Clamp-Path"],
                    r1_cnf_gauss=r1_arms["CNF-Gauss"],
                    r1_cnf_biharm=r1_arms["CNF-Biharm"],
                    r2_clamp_final_20=r2_arms["Clamp-Final(20h)"],
                    r2_cnf_biharm_20=r2_arms["CNF-Biharm(20h)"],
                )

    summary = {
        "schema": "gcnf-deformation-final-v1",
        "device": args.device,
        "cuda_name": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
        "total_wall_seconds": time.perf_counter() - t_global,
        "n_samples": args.n_samples,
        "n_steps": args.n_steps,
        "seed": args.seed,
        "regime1_summary": {
            "tier1_strict_unseen": summarize_regime1(conditions, "tier1_strict_unseen"),
            "tier2_flow_unseen": summarize_regime1(conditions, "tier2_flow_unseen"),
            "all_8_identities": summarize_regime1(conditions, None),
        },
        "regime2_tier1_large": regime2_results,
        "conditions": conditions,
    }
    out_json = args.out_dir / "results.json"
    out_bytes = (json.dumps(summary, indent=2) + "\n").encode("utf-8")
    out_json.write_bytes(out_bytes)

    manifest = {
        "results_json": "results.json",
        "results_sha256": _sha_text_lf(out_json),
        "hash_normalization": "lf_for_text_raw_for_npz",
        "tier1_npz_hashes": {p.name: sha256_file(p) for p in sorted(cache_dir.glob("*.npz"))},
        "code_hashes": {p.name: _sha_text_lf(p) for p in sorted(MOD_DIR.glob("*.py"))},
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nDONE in {summary['total_wall_seconds']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()

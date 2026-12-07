"""Whole-mesh and local quality metrics, valid diversity, and paired bootstrap CI."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np


def face_normals_and_areas(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norms
    normals = np.divide(
        cross, norms[:, None], out=np.zeros_like(cross), where=norms[:, None] > 1e-15
    )
    return normals, areas


def build_interior_edge_face_pairs(faces: np.ndarray) -> np.ndarray:
    """Return [E_int, 2] pairs of face indices sharing an undirected edge."""
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for f_idx, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (int(u), int(v)) if u < v else (int(v), int(u))
            edge_to_faces.setdefault(key, []).append(f_idx)
    pairs = [fl[:2] for fl in edge_to_faces.values() if len(fl) == 2]
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(pairs, dtype=np.int64)


def dihedral_angles_deg(normals: np.ndarray, face_pairs: np.ndarray) -> np.ndarray:
    if len(face_pairs) == 0:
        return np.zeros(0, dtype=np.float64)
    dots = np.sum(normals[face_pairs[:, 0]] * normals[face_pairs[:, 1]], axis=1)
    dots = np.clip(dots, -1.0, 1.0)
    return np.degrees(np.arccos(dots))


def count_nonadjacent_self_intersections(verts: np.ndarray, faces: np.ndarray) -> int:
    """Count Open3D self-intersecting triangle pairs excluding vertex-sharing faces."""
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts.astype(np.float64)),
        o3d.utility.Vector3iVector(faces.astype(np.int32)),
    )
    pairs = np.asarray(mesh.get_self_intersecting_triangles(), dtype=np.int64)
    if pairs.size == 0:
        return 0
    f0 = faces[pairs[:, 0]]
    f1 = faces[pairs[:, 1]]
    shared = (f0[:, :, None] == f1[:, None, :]).any(axis=(1, 2))
    return int((~shared).sum())


def evaluate_arm_metrics(
    src_norm: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    handle_idx: np.ndarray,
    target_disp_norm: np.ndarray,
    gt_disp_norm: np.ndarray,
    pred_disp_norm: np.ndarray,
    *,
    face_pairs: np.ndarray | None = None,
    handle_tol: float = 1e-5,
    compute_crossings: bool = True,
) -> dict[str, Any]:
    """Evaluate local handle precision + whole-mesh quality + valid diversity."""
    S = pred_disp_norm.shape[0]
    in_face = np.zeros(len(src_norm), dtype=bool)
    in_face[faces.ravel()] = True
    is_handle = np.zeros(len(src_norm), dtype=bool)
    is_handle[handle_idx] = True
    free_mask = in_face & (~is_handle)
    onering_e = is_handle[edges[:, 0]] | is_handle[edges[:, 1]]
    onering_f = is_handle[faces[:, 0]] | is_handle[faces[:, 1]] | is_handle[faces[:, 2]]

    if face_pairs is None:
        face_pairs = build_interior_edge_face_pairs(faces)

    src_n, src_a = face_normals_and_areas(src_norm, faces)
    gt_v = src_norm + gt_disp_norm
    gt_n, gt_a = face_normals_and_areas(gt_v, faces)
    gt_e = np.linalg.norm(gt_v[edges[:, 1]] - gt_v[edges[:, 0]], axis=1)
    gt_dih = dihedral_angles_deg(gt_n, face_pairs)

    per_sample: list[dict[str, Any]] = []
    valid_flags: list[bool] = []

    for s in range(S):
        disp = pred_disp_norm[s]
        verts = src_norm + disp
        h_errs = np.linalg.norm(disp[handle_idx] - target_disp_norm, axis=-1)
        h_max = float(h_errs.max())
        h_mean = float(h_errs.mean())
        f_rmse = float(
            np.sqrt(np.mean(np.sum((disp[free_mask] - gt_disp_norm[free_mask]) ** 2, axis=-1)))
        )

        n, a = face_normals_and_areas(verts, faces)
        e = np.linalg.norm(verts[edges[:, 1]] - verts[edges[:, 0]], axis=1)
        dih = dihedral_angles_deg(n, face_pairs)

        ve = (gt_e > 1e-12) & (e > 1e-12)
        va = (gt_a > 1e-12) & (a > 1e-12)
        edge_gt95 = float(np.exp(np.percentile(np.abs(np.log(e[ve] / gt_e[ve])), 95)))
        area_gt95 = float(np.exp(np.percentile(np.abs(np.log(a[va] / gt_a[va])), 95)))
        e1_m = ve & onering_e
        a1_m = va & onering_f
        onering_e95 = float(np.exp(np.percentile(np.abs(np.log(e[e1_m] / gt_e[e1_m])), 95)))
        onering_a95 = float(np.exp(np.percentile(np.abs(np.log(a[a1_m] / gt_a[a1_m])), 95)))
        dih_mae = float(np.mean(np.abs(dih - gt_dih))) if len(dih) > 0 else 0.0
        flips = int((np.sum(n * src_n, axis=1) <= 0.0).sum())
        degen = int((a <= 1e-12).sum())
        cross = count_nonadjacent_self_intersections(verts, faces) if compute_crossings else -1

        is_valid = (h_max <= handle_tol) and (degen == 0)
        valid_flags.append(is_valid)
        per_sample.append(
            {
                "sample": s,
                "handle_max_err": h_max,
                "handle_mean_err": h_mean,
                "free_rmse": f_rmse,
                "edge_gt_p95": edge_gt95,
                "area_gt_p95": area_gt95,
                "onering_edge_gt_p95": onering_e95,
                "onering_area_gt_p95": onering_a95,
                "dihedral_mae_deg": dih_mae,
                "normal_flips": flips,
                "degen_faces": degen,
                "crossings": cross,
                "valid": is_valid,
            }
        )

    all_pair_rmses = []
    valid_pair_rmses = []
    if S > 1:
        for i, j in combinations(range(S), 2):
            diff = pred_disp_norm[i, free_mask] - pred_disp_norm[j, free_mask]
            pr = float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))
            all_pair_rmses.append(pr)
            if valid_flags[i] and valid_flags[j]:
                valid_pair_rmses.append(pr)

    def _med(key: str) -> float:
        return float(np.median([x[key] for x in per_sample]))

    return {
        "n_samples": S,
        "handle_max_err": float(max(x["handle_max_err"] for x in per_sample)),
        "handle_pass_count": int(sum(x["handle_max_err"] <= handle_tol for x in per_sample)),
        "free_rmse_med": _med("free_rmse"),
        "edge_gt_p95_med": _med("edge_gt_p95"),
        "area_gt_p95_med": _med("area_gt_p95"),
        "onering_edge_gt_p95_med": _med("onering_edge_gt_p95"),
        "onering_area_gt_p95_med": _med("onering_area_gt_p95"),
        "dihedral_mae_deg_med": _med("dihedral_mae_deg"),
        "normal_flips_med": _med("normal_flips"),
        "degen_total": int(sum(x["degen_faces"] for x in per_sample)),
        "crossings_total": int(sum(x["crossings"] for x in per_sample))
        if compute_crossings
        else -1,
        "pair_rmse_med": float(np.median(all_pair_rmses)) if all_pair_rmses else 0.0,
        "valid_pair_count": len(valid_pair_rmses),
        "valid_pair_rmse_med": float(np.median(valid_pair_rmses)) if valid_pair_rmses else 0.0,
        "per_sample": per_sample,
    }


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_resamples: int = 10000,
    seed: int = 111,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(a - b) and win rate (a < b)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "wins_a_lower": int((diff < 0.0).sum()),
        "total": int(n),
    }

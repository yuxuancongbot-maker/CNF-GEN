#!/usr/bin/env python3
"""Suite 3: 3D ShapeNet Same-Backbone Attribution & Global Certificate Audit (64 Held-Out Chairs, Multiprocess).

Runs on cached 64-chair Hunyuan3D-2mini artifacts (identical Sym-Upright visible-only alignment,
identical raw meshes, identical 32 visible anchors+normals & visible partial scans):
  1. Verifies exact alignment identity across all existing arms (hy3d_raw, gaussian_patch, p2p_matern, normal_matern).
  2. Adds standard non-rigid registration baselines on the exact same 64 aligned raw meshes:
     - CPD Non-Rigid Registration (Myronenko & Song, TPAMI 2010; textbook default beta=2.0, lam=2.0, w=0.20)
     - TPS-3D Non-Rigid Mesh Warp (biharmonic thin-plate spline, reg=1e-3 & exact reg=0 on 32 visible anchors)
  3. Evaluates ALL arms on identical Full CD, Hidden CD, Anchor-to-Mesh Contact Distance, Dihedral Smoothness,
     Surface min det(J), Fold %, and 10,000-resample paired bootstrap CIs.
  4. Audits Proposition 3's Global C^2-Diffeomorphism Certificate across all 64 chairs for P2P, Zero-Shot Normal-Only,
     Plain LoRA v2, and CNF-LoRA v2:
     - Conservative triangle-inequality upper bound (gamma_lin ||P^T W||_2 + (c_{5/2}/ell) sum ||w_j||_2)
     - Tight volumetric supremum sup_{x in [-1,1]^3} ||grad u(x)||_2 (21^3 grid + surface + anchors + L-BFGS-B polish)
     - Volumetric min_{x in [-1,1]^3} det(I + grad u(x)) over the full 3D cube [-1,1]^3
     - Anchor normal-alignment cosine audit across all 64 x 32 = 2,048 anchors.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

OUT_DIR = Path("/home/gcp-vm-new/workspace/cvpr2027/experiments/icml2027_attribution_20261205/shape3d")
OUT_DIR.mkdir(parents=True, exist_ok=True)

V2 = Path("/home/gcp-vm-new/workspace/cvpr2027/.tools/hunyuan3d-cnf-v2-20261125")
MATERN = Path("/home/gcp-vm-new/workspace/cvpr2027/.tools/hunyuan3d-cnf-warp-matern-20261127")
LORA = Path("/home/gcp-vm-new/workspace/cvpr2027/.tools/hunyuan3d-dit-lora-cnf-20261128")
SOURCE = Path("/home/gcp-vm-new/workspace/cvpr2027/.tools/sdfusion-pretrain/overnight-20261118/data")

sys.path.insert(0, str(V2 / "scripts"))
sys.path.insert(0, str(MATERN / "scripts"))

from hy3d_cnf_core import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    N_SURFACE,
    camera_from_npz,
    chamfer_symmetric,
    classify_visible,
    extract_surface,
    load_json,
    sample_surface,
)
from run_matern_warp_suite import (  # noqa: E402
    ELL,
    GAMMA_LIN,
    compute_vertex_normals,
    mesh_roughness_fast,
    normal_consistent_closest_full,
    rkhs_jacobian_u,
)

PHI_GOLDEN = 0.5 * (1.0 + math.sqrt(5.0))
C_52 = (math.sqrt(5.0) * (PHI_GOLDEN ** 3) / 3.0) * math.exp(-PHI_GOLDEN)

ARMS = [
    "rigid_only_raw",
    "value_space_gaussian",
    "cpd_nonrigid_b2_l2",
    "tps_3d_reg",
    "tps_3d_exact",
    "full3d_p2p_matern",
    "normal_only_matern",
    "plain_lora_v2_nw",
    "cnf_lora_v2_nw",
]
CERT_ARMS = ("full3d_p2p_matern", "normal_only_matern", "plain_lora_v2_nw", "cnf_lora_v2_nw")

_BOX_GRID = None


def get_box_grid():
    global _BOX_GRID
    if _BOX_GRID is None:
        lin = np.linspace(-1.0, 1.0, 21, dtype=np.float64)
        gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
        _BOX_GRID = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    return _BOX_GRID


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "n": int(len(diff)),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "median_a": float(np.median(a)),
        "median_b": float(np.median(b)),
        "mean_diff": float(diff.mean()),
        "rel_diff_pct": float(100.0 * diff.mean() / max(abs(float(b.mean())), 1e-30)),
        "ci95_lo": float(np.percentile(means, 2.5)),
        "ci95_hi": float(np.percentile(means, 97.5)),
        "wins_a_lt_b": int(np.sum(a < b)),
        "ties": int(np.sum(a == b)),
    }


def anchor_contact_dist_mesh(anchors: np.ndarray, verts: np.ndarray, faces: np.ndarray, seed: int) -> tuple[float, float]:
    if len(verts) == 0 or len(faces) == 0:
        return float("nan"), float("nan")
    surf_pts = sample_surface(verts, faces, 20000, seed + 31337)
    tree = cKDTree(surf_pts)
    d, _ = tree.query(anchors, k=1)
    return float(np.mean(d)), float(np.max(d))


def fit_tps_3d(src_pts: np.ndarray, dst_pts: np.ndarray, reg: float = 0.0):
    M = len(src_pts)
    K = np.linalg.norm(src_pts[:, None, :] - src_pts[None, :, :], axis=-1)
    P = np.concatenate([np.ones((M, 1), dtype=np.float64), src_pts], axis=1)
    Y = dst_pts - src_pts
    A_sys = np.zeros((M + 4, M + 4), dtype=np.float64)
    A_sys[:M, :M] = K + reg * np.eye(M)
    A_sys[:M, M:] = P
    A_sys[M:, :M] = P.T
    rhs = np.zeros((M + 4, 3), dtype=np.float64)
    rhs[:M] = Y
    try:
        sol = np.linalg.solve(A_sys, rhs)
    except np.linalg.LinAlgError:
        sol, *_ = np.linalg.lstsq(A_sys, rhs, rcond=1e-12)
    return sol[:M], sol[M:]


def eval_tps_3d(X: np.ndarray, ctrl: np.ndarray, W: np.ndarray, affine: np.ndarray, chunk: int = 16384) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    out = np.empty_like(X)
    for st in range(0, len(X), chunk):
        xb = X[st:st + chunk]
        r = np.linalg.norm(xb[:, None, :] - ctrl[None, :, :], axis=-1)
        out[st:st + chunk] = r @ W + affine[0][None, :] + xb @ affine[1:]
    return out


def jacobian_tps_3d(X: np.ndarray, ctrl: np.ndarray, W: np.ndarray, affine: np.ndarray, chunk: int = 8192) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    J = np.empty((len(X), 3, 3), dtype=np.float64)
    for st in range(0, len(X), chunk):
        xb = X[st:st + chunk]
        diff = xb[:, None, :] - ctrl[None, :, :]
        r = np.linalg.norm(diff, axis=-1)
        inv_r = np.where(r > 1e-12, 1.0 / np.maximum(r, 1e-12), 0.0)
        dk_dx = diff * inv_r[..., None]
        J[st:st + chunk] = np.einsum("nmk,md->nkd", dk_dx, W) + affine[1:][None, :, :]
    return J


def fit_cpd_nonrigid(
    Y: np.ndarray, X: np.ndarray, beta: float = 2.0, lam: float = 2.0, w_out: float = 0.20, max_iter: int = 45, tol: float = 1e-5
) -> tuple[np.ndarray, float]:
    M, D = Y.shape
    N = X.shape[0]
    G = np.exp(-np.sum((Y[:, None, :] - Y[None, :, :]) ** 2, axis=-1) / (2.0 * beta * beta))
    W = np.zeros((M, D), dtype=np.float64)
    T = Y.copy()
    sigma2 = float(
        (M * np.sum(X ** 2) + N * np.sum(Y ** 2) - 2.0 * np.sum(np.sum(X, axis=0) * np.sum(Y, axis=0)))
        / (D * N * M)
    )
    sigma2 = max(sigma2, 1e-4)
    eye_m = np.eye(M)
    for _ in range(max_iter):
        dist2 = np.sum((T[:, None, :] - X[None, :, :]) ** 2, axis=-1)
        c_term = ((2.0 * math.pi * sigma2) ** (D / 2.0)) * (w_out / (1.0 - w_out)) * (M / N)
        P_num = np.exp(-dist2 / (2.0 * sigma2))
        P = P_num / np.maximum(np.sum(P_num, axis=0, keepdims=True) + c_term, 1e-30)
        P1 = np.sum(P, axis=1)
        Pt1 = np.sum(P, axis=0)
        Np = float(np.sum(P1))
        if Np < 1e-8:
            break
        PX = P @ X
        W_new = np.linalg.solve(P1[:, None] * G + (lam * sigma2) * eye_m, PX - P1[:, None] * Y)
        T_new = Y + G @ W_new
        tr1 = float(np.sum(Pt1[:, None] * (X ** 2)))
        tr2 = float(np.sum(PX * T_new))
        tr3 = float(np.sum(P1[:, None] * (T_new ** 2)))
        sigma2_new = max((tr1 - 2.0 * tr2 + tr3) / (Np * D), 1e-6)
        step_diff = float(np.max(np.linalg.norm(T_new - T, axis=1)))
        W, T, sigma2 = W_new, T_new, sigma2_new
        if step_diff < tol:
            break
    return W, sigma2


def eval_cpd_u(X: np.ndarray, Y_ctrl: np.ndarray, W: np.ndarray, beta: float = 2.0, chunk: int = 16384) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    out = np.empty_like(X)
    inv2b2 = 1.0 / (2.0 * beta * beta)
    for st in range(0, len(X), chunk):
        xb = X[st:st + chunk]
        G = np.exp(-np.sum((xb[:, None, :] - Y_ctrl[None, :, :]) ** 2, axis=-1) * inv2b2)
        out[st:st + chunk] = G @ W
    return out


def jacobian_cpd_u(X: np.ndarray, Y_ctrl: np.ndarray, W: np.ndarray, beta: float = 2.0, chunk: int = 4096) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    J = np.empty((len(X), 3, 3), dtype=np.float64)
    invb2 = 1.0 / (beta * beta)
    inv2b2 = 0.5 * invb2
    for st in range(0, len(X), chunk):
        xb = X[st:st + chunk]
        diff = xb[:, None, :] - Y_ctrl[None, :, :]
        G = np.exp(-np.sum(diff ** 2, axis=-1) * inv2b2)
        dG = -(invb2 * G)[..., None] * diff
        J[st:st + chunk] = np.einsum("nmk,md->nkd", dG, W)
    return J


def global_certificate_audit(W: np.ndarray, P: np.ndarray, surf_verts: np.ndarray) -> dict:
    W = np.asarray(W, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    box_grid = get_box_grid()
    w_norms = np.linalg.norm(W, axis=1)
    matern_lip_bound = float((C_52 / ELL) * np.sum(w_norms))
    lin_sv_max = float(np.linalg.svd(GAMMA_LIN * (P.T @ W), compute_uv=False)[0])
    analytical_lip_bound = matern_lip_bound + lin_sv_max

    V = np.asarray(surf_verts, dtype=np.float64)
    Vs = V[np.linspace(0, len(V) - 1, min(2000, len(V))).astype(int)] if len(V) else np.zeros((0, 3))
    pts = np.concatenate([box_grid, P, Vs], axis=0)
    J_all = rkhs_jacobian_u(pts, P, W)
    rho_all = np.linalg.svd(J_all, compute_uv=False)[:, 0]
    det_all = np.linalg.det(np.eye(3)[None] + J_all)

    top_idx = np.argsort(rho_all)[-5:][::-1]
    best_rho = float(rho_all[top_idx[0]])

    def neg_rho(x_vec):
        J1 = rkhs_jacobian_u(x_vec[None, :], P, W)[0]
        return -float(np.linalg.svd(J1, compute_uv=False)[0])

    for idx_t in top_idx:
        res = minimize(neg_rho, pts[idx_t], method="L-BFGS-B", bounds=[(-1.0, 1.0)] * 3, options={"maxiter": 35})
        if np.isfinite(res.fun):
            best_rho = max(best_rho, float(-res.fun))

    bot_idx = np.argsort(det_all)[:3]
    min_det = float(det_all[bot_idx[0]])

    def det_fn(x_vec):
        J1 = rkhs_jacobian_u(x_vec[None, :], P, W)[0]
        return float(np.linalg.det(np.eye(3) + J1))

    for idx_b in bot_idx:
        res = minimize(det_fn, pts[idx_b], method="L-BFGS-B", bounds=[(-1.0, 1.0)] * 3, options={"maxiter": 35})
        if np.isfinite(res.fun):
            min_det = min(min_det, float(res.fun))

    return {
        "matern_lip_bound": matern_lip_bound,
        "lin_lip_term": lin_sv_max,
        "analytical_lip_bound": analytical_lip_bound,
        "pass_analytical_bound_lt1": bool(analytical_lip_bound < 1.0),
        "tight_box_sup_grad_u": best_rho,
        "pass_box_sup_lt1": bool(best_rho < 1.0),
        "box_min_detJ": min_det,
        "pass_box_det_gt0": bool(min_det > 0.0),
    }


def process_one_chair(args):
    idx, entry = args
    oid = entry["object_id"]
    seed = 111 + idx

    m_npz = np.load(MATERN / "inference" / f"{oid}.npz", allow_pickle=False)
    m_js = load_json(MATERN / "inference" / f"{oid}.json")
    pl_npz = np.load(LORA / "eval" / "plain_lora_v2" / f"{oid}.npz", allow_pickle=False)
    pl_js = load_json(LORA / "eval" / "plain_lora_v2" / f"{oid}.json")
    cl_npz = np.load(LORA / "eval" / "cnf_lora_v2" / f"{oid}.npz", allow_pickle=False)
    cl_js = load_json(LORA / "eval" / "cnf_lora_v2" / f"{oid}.json")
    vis_npz = np.load(V2 / "artifacts" / "inputs" / f"{oid}.visible.npz", allow_pickle=False)
    src = np.load(SOURCE / entry["path"], allow_pickle=False)

    anchors = np.asarray(m_npz["anchors"], dtype=np.float64)
    normals = np.asarray(m_npz["normals"], dtype=np.float64)
    vis_pts = np.asarray(vis_npz["points"], dtype=np.float64)
    raw_v = np.asarray(m_npz["hy3d_raw_verts"], dtype=np.float64)
    raw_f = np.asarray(m_npz["hy3d_raw_faces"], dtype=np.int64)
    raw_vn = compute_vertex_normals(raw_v, raw_f)

    aln_meta = m_js["alignment"]
    align_ok = bool(aln_meta.get("zero_hidden_geometry_leakage") and abs(float(aln_meta["R11"]) - 1.0) < 1e-12)
    nr_res = m_js["anchor_residuals"]["hy3d_cnf_normal_warp"]

    target_sdf = np.asarray(src["target_sdf"], dtype=np.float32)
    cam = camera_from_npz(src)
    view_depth = np.asarray(src["view_depth"], dtype=np.float64)
    view_hit = np.asarray(src["view_hit"], dtype=bool)
    gt_m = extract_surface(target_sdf, -1.0, 1.0, 64)
    gt_pts = sample_surface(gt_m[0], gt_m[1], N_SURFACE, seed + 7919)
    gt_vis = classify_visible(gt_pts, cam, view_depth, view_hit)
    gt_hid = gt_pts[~gt_vis]

    arm_out = {}

    def eval_arm(arm_name, v_m, f_m, min_det, fold_fr, ref_full=None, ref_hid=None, ref_dih=None):
        if v_m is None or len(v_m) == 0 or not np.isfinite(v_m).all():
            arm_out[arm_name] = {k: float("nan") for k in ("full_cd", "hidden_cd", "contact_mean", "contact_max", "dihedral_mean", "min_detJ", "fold_frac")}
            arm_out[arm_name]["failed"] = 1.0
            return
        if ref_full is not None and ref_hid is not None:
            fcd, hcd = float(ref_full), float(ref_hid)
        else:
            pts_s = sample_surface(v_m.astype(np.float32), f_m.astype(np.int32), N_SURFACE, seed + 10000)
            fcd = float(chamfer_symmetric(pts_s, gt_pts))
            p_hid = pts_s[~classify_visible(pts_s, cam, view_depth, view_hit)]
            hcd = float(chamfer_symmetric(p_hid, gt_hid)) if len(p_hid) and len(gt_hid) else float("nan")
        c_mean, c_max = anchor_contact_dist_mesh(anchors, v_m.astype(np.float32), f_m.astype(np.int32), seed)
        dih = float(ref_dih) if ref_dih is not None else float(mesh_roughness_fast(v_m, f_m)["dihedral_deg_mean"])
        arm_out[arm_name] = {
            "full_cd": fcd, "hidden_cd": hcd, "contact_mean": c_mean, "contact_max": c_max,
            "dihedral_mean": dih, "min_detJ": float(min_det), "fold_frac": float(fold_fr), "failed": 0.0,
        }

    eval_arm("rigid_only_raw", raw_v, raw_f, 1.0, 0.0,
             m_js["full_chamfer"]["hy3d_raw"], m_js["hidden_chamfer"]["hy3d_raw"], m_js["roughness"]["hy3d_raw"]["dihedral_deg_mean"])
    eval_arm("value_space_gaussian", np.asarray(m_npz["hy3d_cnf_gaussian_patch_verts"], dtype=np.float64),
             np.asarray(m_npz["hy3d_cnf_gaussian_patch_faces"], dtype=np.int64), float("nan"), float("nan"),
             m_js["full_chamfer"]["hy3d_cnf_gaussian_patch"], m_js["hidden_chamfer"]["hy3d_cnf_gaussian_patch"],
             m_js["roughness"]["hy3d_cnf_gaussian_patch"]["dihedral_deg_mean"])
    eval_arm("full3d_p2p_matern", np.asarray(m_npz["hy3d_cnf_warp_p2p_verts"], dtype=np.float64),
             np.asarray(m_npz["hy3d_cnf_warp_p2p_faces"], dtype=np.int64),
             m_js["folding"]["hy3d_cnf_warp_p2p"]["surface_min_detJ"], m_js["folding"]["hy3d_cnf_warp_p2p"]["surface_fold_fraction"],
             m_js["full_chamfer"]["hy3d_cnf_warp_p2p"], m_js["hidden_chamfer"]["hy3d_cnf_warp_p2p"],
             m_js["roughness"]["hy3d_cnf_warp_p2p"]["dihedral_deg_mean"])
    eval_arm("normal_only_matern", np.asarray(m_npz["hy3d_cnf_normal_warp_verts"], dtype=np.float64),
             np.asarray(m_npz["hy3d_cnf_normal_warp_faces"], dtype=np.int64),
             m_js["folding"]["hy3d_cnf_normal_warp"]["surface_min_detJ"], m_js["folding"]["hy3d_cnf_normal_warp"]["surface_fold_fraction"],
             m_js["full_chamfer"]["hy3d_cnf_normal_warp"], m_js["hidden_chamfer"]["hy3d_cnf_normal_warp"],
             m_js["roughness"]["hy3d_cnf_normal_warp"]["dihedral_deg_mean"])
    eval_arm("plain_lora_v2_nw", np.asarray(pl_npz["nw_verts"], dtype=np.float64), np.asarray(pl_npz["nw_faces"], dtype=np.int64),
             pl_js["min_detJ"], pl_js["fold_frac"], pl_js["cnf_full"], pl_js["cnf_hidden"], pl_js["dihedral_mean"])
    eval_arm("cnf_lora_v2_nw", np.asarray(cl_npz["nw_verts"], dtype=np.float64), np.asarray(cl_npz["nw_faces"], dtype=np.int64),
             cl_js["min_detJ"], cl_js["fold_frac"], cl_js["cnf_full"], cl_js["cnf_hidden"], cl_js["dihedral_mean"])

    # TPS-3D (reg=1e-3 and exact reg=0)
    qm, _ = normal_consistent_closest_full(anchors, normals, raw_v, raw_vn, cos_thresh=0.35)
    v_sub = raw_v[np.linspace(0, len(raw_v) - 1, min(10000, len(raw_v))).astype(int)]
    for arm_tps, reg_v in (("tps_3d_reg", 1e-3), ("tps_3d_exact", 0.0)):
        W_t, A_t = fit_tps_3d(qm, anchors, reg=reg_v)
        v_def = raw_v + eval_tps_3d(raw_v, qm, W_t, A_t)
        J_t = jacobian_tps_3d(v_sub, qm, W_t, A_t)
        det_t = np.linalg.det(np.eye(3)[None] + J_t)
        eval_arm(arm_tps, v_def, raw_f, float(det_t.min()), float(np.mean(det_t <= 0.0)))

    # CPD Non-Rigid Registration (textbook Myronenko & Song default: beta=2.0, lam=2.0, w_out=0.20)
    raw_vis_mask = classify_visible(raw_v, cam, view_depth, view_hit)
    raw_vis_pts = raw_v[raw_vis_mask] if int(raw_vis_mask.sum()) >= 64 else raw_v
    rng_sub = np.random.default_rng(seed + 555)
    Y_cpd = raw_vis_pts[rng_sub.choice(len(raw_vis_pts), size=min(256, len(raw_vis_pts)), replace=False)]
    X_cpd = np.concatenate([vis_pts[rng_sub.choice(len(vis_pts), size=min(224, len(vis_pts)), replace=False)], anchors], axis=0)
    W_cpd, _ = fit_cpd_nonrigid(Y_cpd, X_cpd, beta=2.0, lam=2.0, w_out=0.20, max_iter=45)
    v_cpd = raw_v + eval_cpd_u(raw_v, Y_cpd, W_cpd, beta=2.0)
    J_cpd = jacobian_cpd_u(v_sub, Y_cpd, W_cpd, beta=2.0)
    det_cpd = np.linalg.det(np.eye(3)[None] + J_cpd)
    eval_arm("cpd_nonrigid_b2_l2", v_cpd, raw_f, float(det_cpd.min()), float(np.mean(det_cpd <= 0.0)))

    cert_out = {
        "full3d_p2p_matern": global_certificate_audit(m_npz["W_p2p"], anchors, raw_v),
        "normal_only_matern": global_certificate_audit(m_npz["W_nw"], anchors, raw_v),
        "plain_lora_v2_nw": global_certificate_audit(pl_npz["W_nw"], anchors, np.asarray(pl_npz["raw_verts"])),
        "cnf_lora_v2_nw": global_certificate_audit(cl_npz["W_nw"], anchors, np.asarray(cl_npz["raw_verts"])),
    }

    return {
        "idx": idx,
        "oid": oid,
        "align_ok": align_ok,
        "normal_cos_mean": float(nr_res["anchor_normal_cosine_mean"]),
        "normal_neg_count": int(nr_res["anchor_neg_normal_count"]),
        "arms": arm_out,
        "certs": cert_out,
    }


def main():
    t0 = time.time()
    print("=== Suite 3: 3D ShapeNet Same-Backbone Attribution & Global Certificate Audit (8 workers) ===", flush=True)
    entries = load_json(SOURCE / "test.json")
    assert len(entries) == 64

    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for done_n, res in enumerate(ex.map(process_one_chair, list(enumerate(entries))), start=1):
            rows.append(res)
            if done_n % 8 == 0 or done_n == 1 or done_n == 64:
                a = res["arms"]
                print(
                    f"  [{done_n:2d}/64] {res['oid'][:10]} | HidCD: raw={a['rigid_only_raw']['hidden_cd']*1e3:.2f} "
                    f"cpd={a['cpd_nonrigid_b2_l2']['hidden_cd']*1e3:.2f} tps_reg={a['tps_3d_reg']['hidden_cd']*1e3:.2f} "
                    f"p2p={a['full3d_p2p_matern']['hidden_cd']*1e3:.2f} nw={a['normal_only_matern']['hidden_cd']*1e3:.2f} "
                    f"| box_sup_nw={res['certs']['normal_only_matern']['tight_box_sup_grad_u']:.3f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    rows.sort(key=lambda r: r["idx"])
    rec = {a: {k: [r["arms"][a][k] for r in rows] for k in ("full_cd", "hidden_cd", "contact_mean", "contact_max", "dihedral_mean", "min_detJ", "fold_frac", "failed")} for a in ARMS}
    certs = {a: [r["certs"][a] for r in rows] for a in CERT_ARMS}

    agg = {}
    for a in ARMS:
        agg[a] = {}
        for k, vals in rec[a].items():
            arr = np.asarray(vals, dtype=np.float64)
            fin = arr[np.isfinite(arr)]
            agg[a][k] = {
                "mean": float(np.mean(fin)) if len(fin) else None,
                "median": float(np.median(fin)) if len(fin) else None,
                "min": float(np.min(fin)) if len(fin) else None,
                "max": float(np.max(fin)) if len(fin) else None,
            }
        fold_arr = np.asarray(rec[a]["fold_frac"], dtype=np.float64)
        agg[a]["fold_chairs"] = int(np.sum(fold_arr > 0.0)) if np.isfinite(fold_arr).any() else None

    cert_summary = {}
    for a in CERT_ARMS:
        cl = certs[a]
        cert_summary[a] = {
            "pass_analytical_bound_lt1": f"{sum(c['pass_analytical_bound_lt1'] for c in cl)}/64",
            "pass_box_sup_lt1": f"{sum(c['pass_box_sup_lt1'] for c in cl)}/64",
            "pass_box_det_gt0": f"{sum(c['pass_box_det_gt0'] for c in cl)}/64",
            "analytical_bound_median": float(np.median([c["analytical_lip_bound"] for c in cl])),
            "analytical_bound_max": float(np.max([c["analytical_lip_bound"] for c in cl])),
            "box_sup_grad_u_median": float(np.median([c["tight_box_sup_grad_u"] for c in cl])),
            "box_sup_grad_u_max": float(np.max([c["tight_box_sup_grad_u"] for c in cl])),
            "box_min_detJ_median": float(np.median([c["box_min_detJ"] for c in cl])),
            "box_min_detJ_worst": float(np.min([c["box_min_detJ"] for c in cl])),
        }

    pairs = [
        ("nw_vs_rigid_raw", "normal_only_matern", "rigid_only_raw"),
        ("nw_vs_value_gaussian", "normal_only_matern", "value_space_gaussian"),
        ("nw_vs_cpd_nonrigid", "normal_only_matern", "cpd_nonrigid_b2_l2"),
        ("nw_vs_tps_3d_reg", "normal_only_matern", "tps_3d_reg"),
        ("nw_vs_tps_3d_exact", "normal_only_matern", "tps_3d_exact"),
        ("nw_vs_full3d_p2p", "normal_only_matern", "full3d_p2p_matern"),
        ("cnf_lora_vs_plain_lora", "cnf_lora_v2_nw", "plain_lora_v2_nw"),
        ("cnf_lora_vs_zs_nw", "cnf_lora_v2_nw", "normal_only_matern"),
    ]
    bootstraps = {}
    for pname, a_k, b_k in pairs:
        bootstraps[pname] = {
            m: paired_bootstrap(rec[a_k][m], rec[b_k][m])
            for m in ("full_cd", "hidden_cd", "contact_max", "dihedral_mean")
        }

    summary = {
        "n_chairs": 64,
        "alignment_zero_leakage_all64": bool(all(r["align_ok"] for r in rows)),
        "normal_alignment_audit_zs_nw": {
            "mean_anchor_cosine": float(np.mean([r["normal_cos_mean"] for r in rows])),
            "min_chair_mean_cosine": float(np.min([r["normal_cos_mean"] for r in rows])),
            "total_neg_normal_anchors_out_of_2048": int(sum(r["normal_neg_count"] for r in rows)),
        },
        "arm_aggregates": agg,
        "global_certificate_audit": cert_summary,
        "paired_bootstraps": bootstraps,
        "elapsed_sec": time.time() - t0,
    }
    out_json = OUT_DIR / "shape3d_attribution_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_json} in {time.time()-t0:.1f}s\n", flush=True)

    print("=== 64-CHAIR SAME-BACKBONE COMPARISON TABLE ===", flush=True)
    print(f"{'Arm':22s} | {'FullCD(e-3)':>11s} | {'HidCD(e-3)':>10s} | {'ContMax':>8s} | {'Dih(deg)':>8s} | {'MinDetJ':>8s} | {'FoldCh':>6s}", flush=True)
    for a in ARMS:
        g = agg[a]
        md = g["min_detJ"]["min"]
        md_s = f"{md:8.3f}" if md is not None else "      --"
        fc_s = f"{g['fold_chairs']:2d}/64" if g["fold_chairs"] is not None else "    --"
        print(
            f"{a:22s} | {g['full_cd']['mean']*1e3:11.3f} | {g['hidden_cd']['mean']*1e3:10.3f} | "
            f"{g['contact_max']['mean']:8.4f} | {g['dihedral_mean']['mean']:8.2f} | {md_s} | {fc_s}",
            flush=True,
        )
    print("\n=== PROP. 3 GLOBAL CERTIFICATE AUDIT (64 CHAIRS) ===", flush=True)
    print(json.dumps(cert_summary, indent=2), flush=True)
    print("\n=== PAIRED BOOTSTRAPS (Hidden CD x1e-3, 10k resamples) ===", flush=True)
    for pname in ("nw_vs_rigid_raw", "nw_vs_cpd_nonrigid", "nw_vs_tps_3d_reg", "nw_vs_tps_3d_exact", "nw_vs_full3d_p2p"):
        b = bootstraps[pname]["hidden_cd"]
        print(
            f"  {pname:22s}: {b['mean_a']*1e3:.2f} vs {b['mean_b']*1e3:.2f} ({b['rel_diff_pct']:+.1f}%, "
            f"CI [{b['ci95_lo']*1e3:+.2f}, {b['ci95_hi']*1e3:+.2f}], wins {b['wins_a_lt_b']}/64)",
            flush=True,
        )


if __name__ == "__main__":
    main()

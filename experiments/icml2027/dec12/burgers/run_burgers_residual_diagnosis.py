#!/usr/bin/env python3
"""Burgers reviewer residual diagnosis (no training).

Runs with existing MLP checkpoints only. Compares Sobolev (v3) vs adaptive
tensor cubic B-spline basis under identical seed/noise/protocol.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

# Limit CPU BLAS threads before numpy/torch import-heavy work.
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "3")

import h5py
import numpy as np
import torch

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = OUT_DIR / "status.md"
LOG_PATH = OUT_DIR / "run.log"

from icml_paths import ARCHIVE as SRC_INPUT
import run_burgers_attribution as attr02

ATTR_DIR = SRC_INPUT / "experiments/icml2027_attribution_20261205"
BURG_DIR = SRC_INPUT / ".tools/burgers-neural-basis-20261201"
from run_burgers_neural_cnf import (  # noqa: E402
    DATA_PATH,
    DIM,
    DT_PHYS,
    DT_SCRIPT,
    DX,
    EULER_STEPS,
    KT,
    N_COND,
    N_TRAIN,
    NSAMP,
    NT_FULL,
    NU,
    NX,
    NX_FULL,
    SEED_EVAL_OFFSET,
    TEST_START,
    project_standardized,
)
from run_burgers_v3_unified import build_v3_model, TAU  # noqa: E402

N_TEST = 500
SEED = 211
BOOT = 10000
DEVICE = "cuda"

# Checkpoints (existing)
V3_MLP_CKPT = BURG_DIR / "checkpoints_v3" / "v3_mlp_hybrid.pt"
BS_MLP_CKPT = ATTR_DIR / "burgers" / "checkpoints" / "bspline_tau01_mlp_hybrid.pt"
V2_BASIS_NPZ = BURG_DIR / "outputs_v2" / "burgers_v2_sobolev_pca.npz"

EXPECTED_LEGACY = {
    "sobolev_mlp_stepwise_qr_burg_script_test500": 24.834373997554227,
    "bspline_mlp_stepwise_qr_burg_script_test500": 17.267854203042624,
}


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = BOOT, seed: int = 2027) -> dict:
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
        "mean_diff_a_minus_b": float(diff.mean()),
        "ci95_lo": float(np.percentile(means, 2.5)),
        "ci95_hi": float(np.percentile(means, 97.5)),
        "wins_a_lt_b": int(np.sum(a < b)),
        "wins_b_lt_a": int(np.sum(b < a)),
        "ties": int(np.sum(a == b)),
    }


def make_off_anchor_mask(t_idx: np.ndarray, x_idx: np.ndarray) -> np.ndarray:
    """True on unobserved/off-anchor nodes, False on observed anchors."""
    mask = np.ones((NT_FULL, NX_FULL), dtype=bool)
    mask[np.ix_(t_idx, x_idx)] = False
    return mask


def load_basis_v3():
    with np.load(V2_BASIS_NPZ, allow_pickle=False) as d:
        Phi = np.ascontiguousarray(d["Phi_orth"], dtype=np.float64)
        Psi = np.ascontiguousarray(d["Psi_orth"], dtype=np.float64)
        U = np.ascontiguousarray(d["U_pca"], dtype=np.float64)
        H = np.ascontiguousarray(d["H_pca"], dtype=np.float64)
        t_idx = np.ascontiguousarray(d["t_idx"], dtype=np.int64)
        x_idx = np.ascontiguousarray(d["x_idx"], dtype=np.int64)
    return {"Phi_orth": Phi, "Psi_orth": Psi, "U_pca": U, "H_pca": H, "t_idx": t_idx, "x_idx": x_idx}


def project_train_9000(Phi_o: np.ndarray, Psi_o: np.ndarray, t_idx: np.ndarray, x_idx: np.ndarray):
    C_orth = np.empty((N_TRAIN, DIM), dtype=np.float64)
    b_tr = np.empty((N_TRAIN, N_COND), dtype=np.float32)
    e_tr = np.empty((N_TRAIN,), dtype=np.float64)
    with h5py.File(DATA_PATH, "r") as f:
        for s in range(0, N_TRAIN, 500):
            e = min(s + 500, N_TRAIN)
            uc = f["tensor"][s:e].astype(np.float64)
            C_orth[s:e] = ((Psi_o.T[None] @ uc) @ Phi_o).reshape(e - s, DIM)
            b_tr[s:e] = uc[:, t_idx, :][:, :, x_idx].reshape(e - s, N_COND).astype(np.float32)
            e_tr[s:e] = np.einsum("ntx,ntx->n", uc, uc)
    return C_orth, b_tr, e_tr


def verify_basis_identity(basis: dict, t_idx: np.ndarray, x_idx: np.ndarray) -> dict:
    Phi, Psi, U, H = basis["Phi_orth"], basis["Psi_orth"], basis["U_pca"], basis["H_pca"]
    # orthonormality
    i_x = Phi.T @ Phi
    i_t = Psi.T @ Psi
    i_u = U.T @ U
    # H identity
    H_orth = np.kron(Psi[t_idx], Phi[x_idx])
    H_recon = H_orth @ U
    # sample projection identity
    with h5py.File(DATA_PATH, "r") as f:
        u0 = f["tensor"][0].astype(np.float64)
    c_orth = (Psi.T @ u0 @ Phi).reshape(-1)
    c_pca = c_orth @ U
    b0 = u0[t_idx][:, x_idx].reshape(-1)
    b_via_h = H @ c_pca
    b_via_direct = H_orth @ c_orth
    # rank/cond
    sv = np.linalg.svd(H, compute_uv=False)
    return {
        "max_abs_PhiT_Phi_minus_I": float(np.max(np.abs(i_x - np.eye(i_x.shape[0])))),
        "max_abs_PsiT_Psi_minus_I": float(np.max(np.abs(i_t - np.eye(i_t.shape[0])))),
        "max_abs_UT_U_minus_I": float(np.max(np.abs(i_u - np.eye(i_u.shape[0])))),
        "max_abs_H_minus_kronPsiPhiU": float(np.max(np.abs(H - H_recon))),
        "max_abs_Hc_minus_anchor_sample0": float(np.max(np.abs(b_via_h - b0))),
        "max_abs_Horth_corth_minus_anchor_sample0": float(np.max(np.abs(b_via_direct - b0))),
        "max_abs_Hc_minus_Horth_corth_sample0": float(np.max(np.abs(b_via_h - b_via_direct))),
        "rank_H": int((sv > sv[0] * max(H.shape) * np.finfo(np.float64).eps).sum()),
        "cond_H": float(sv[0] / sv[-1]),
    }


def verify_bspline_reconstruction(bs: dict, t_idx: np.ndarray, x_idx: np.ndarray) -> dict:
    # Rebuild basis and compare to cached/object values.
    rebuilt = attr02.build_adaptive_tensor_bspline_basis(
        t_idx, x_idx, lambda P, T: project_train_9000(P, T, t_idx, x_idx)
    )
    cmp = {}
    for k in ["Phi_orth", "Psi_orth", "U_pca", "H_pca", "C_pca", "b_train", "energy_train"]:
        a = np.asarray(bs[k])
        b = np.asarray(rebuilt[k])
        cmp[k] = {
            "shape": list(a.shape),
            "max_abs_diff": float(np.max(np.abs(a - b))),
            "allclose_rtol1e-10_atol1e-10": bool(np.allclose(a, b, rtol=1e-10, atol=1e-10)),
        }
    # sign/rotation ambiguity in PCA eigenvectors is possible only if reconstruction differs by eig order;
    # but deterministic eigh+argsort should match exactly.
    return cmp



# Removed unused local BSpline fallback; original attr02.build_adaptive_tensor_bspline_basis is used.


def load_test_fields(n_test: int, t_idx: np.ndarray, x_idx: np.ndarray):
    with h5py.File(DATA_PATH, "r") as f:
        u = f["tensor"][TEST_START:TEST_START + n_test].astype(np.float64)
        x_coord = np.asarray(f["x-coordinate"][:], dtype=np.float64)
        t_coord = np.asarray(f["t-coordinate"][:], dtype=np.float64)
        attrs = {k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items()}
    b = u[:, t_idx, :][:, :, x_idx].reshape(n_test, N_COND)
    return u, b, x_coord, t_coord, attrs


def verify_coordinates(x_coord: np.ndarray, t_coord: np.ndarray) -> dict:
    dx = np.diff(x_coord)
    dt = np.diff(t_coord)
    x_expected = (np.arange(NX_FULL, dtype=np.float64) + 0.5) / NX_FULL  # cell centers
    x_expected2 = np.arange(NX_FULL, dtype=np.float64) / NX_FULL
    # PDEBench burgers file commonly stores cell centers starting at 1/2048-ish; verify actual.
    t_expected = np.arange(len(t_coord), dtype=np.float64) * 0.01
    # duplicate extra time coordinate if present: tensor has 201 steps but t-coordinate has 202
    return {
        "x_shape": list(x_coord.shape),
        "x_min": float(x_coord.min()),
        "x_max": float(x_coord.max()),
        "x_dx_mean": float(dx.mean()),
        "x_dx_std": float(dx.std()),
        "x_first_two": [float(x_coord[0]), float(x_coord[1])],
        "x_last_two": [float(x_coord[-2]), float(x_coord[-1])],
        "x_matches_cell_centers_half_step": bool(np.allclose(x_coord, x_expected, rtol=0, atol=1e-8)),
        "x_matches_grid_start_zero": bool(np.allclose(x_coord, x_expected2, rtol=0, atol=1e-8)),
        "t_shape": list(t_coord.shape),
        "t_min": float(t_coord.min()),
        "t_max": float(t_coord.max()),
        "t_dt_mean": float(dt.mean()),
        "t_dt_std": float(dt.std()),
        "t_first_five": [float(v) for v in t_coord[:5]],
        "t_last_five": [float(v) for v in t_coord[-5:]],
        "t_matches_0_001_200": bool(np.allclose(t_coord[:201], t_expected[:201], rtol=0, atol=1e-8)),
        "tensor_nt": NT_FULL,
        "t_coord_len": int(len(t_coord)),
        "duplicate_extra_time_coordinate_present": bool(len(t_coord) == NT_FULL + 1),
        "extra_time_coordinate_value": float(t_coord[-1]) if len(t_coord) == NT_FULL + 1 else None,
        "extra_matches_last_plus_dt": bool(
            len(t_coord) == NT_FULL + 1 and abs((t_coord[-1] - t_coord[-2]) - (t_coord[-2] - t_coord[-3])) < 1e-8
        ),
        "physical_dt_used_for_canonical": float(DT_PHYS),
        "script_dt_legacy": float(DT_SCRIPT),
        "dx_used_legacy_and_canonical": float(DX),
        "nu_attr_or_config_note": "local file attr Nu=0.01; PDEBench Eq.11 states diffusion coeff is nu/pi in equation but dataset metadata names nu=0.01. This diagnosis uses local effective nu=0.01 consistent with existing code and reports both dt conventions.",
    }


def centered_diff_periodic_x(f: np.ndarray, dx: float) -> np.ndarray:
    # f: (..., nx)
    return (np.roll(f, -1, axis=-1) - np.roll(f, 1, axis=-1)) / (2.0 * dx)


def laplacian_periodic_x(f: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(f, -1, axis=-1) - 2.0 * f + np.roll(f, 1, axis=-1)) / (dx * dx)


def time_diff_physical(f: np.ndarray, dt: float) -> np.ndarray:
    # f: (ns, nt, nx) or (nt,nx); central differences interior, one-sided ends.
    return np.gradient(f, dt, axis=-2)


def canonical_residual_fields(fields: np.ndarray, nu: float = NU, dt: float = DT_PHYS, dx: float = DX) -> dict:
    """Canonical residual on t-interiors.

    fields: (ns, nt, nx) or (nt, nx)
    residual = u_t + d_x(u^2/2) - (nu/pi) * u_xx
    PDEBench Burgers (Appendix D.3 / simulator convention) uses diffusion coeff nu/pi.
    spatial: periodic centered differences.
    time: physical-coordinate derivative via np.gradient (central interior, one-sided ends) then slice interiors.
    Returns dict of arrays.
    """
    f = np.asarray(fields, dtype=np.float64)
    if f.ndim == 2:
        f = f[None]
    # time derivative on full grid then interior
    u_t = np.gradient(f, dt, axis=1)
    flux = 0.5 * f * f
    dflux_dx = centered_diff_periodic_x(flux, dx)
    lap = laplacian_periodic_x(f, dx)
    diff_coeff = nu / math.pi
    diff_term = diff_coeff * lap
    res = u_t + dflux_dx - diff_term
    # interiors only
    sl = (slice(None), slice(1, -1), slice(None))
    return {
        "res": res[sl],
        "u_t": u_t[sl],
        "dflux_dx": dflux_dx[sl],
        "diff_term": diff_term[sl],
        "lap": lap[sl],
        "u": f[sl],
        "diff_coeff_nu_over_pi": np.float64(diff_coeff),
    }


def legacy_burgers_residual(fields: np.ndarray, nu: float = NU, dt_script: float = DT_SCRIPT, dx: float = DX) -> np.ndarray:
    """Legacy metric as in source code: np.gradient everywhere, whole domain."""
    f = np.asarray(fields, dtype=np.float64)
    if f.ndim == 2:
        f = f[None]
    du_dx = np.gradient(f, dx, axis=2)
    d2u = np.gradient(du_dx, dx, axis=2)
    du_dt = np.gradient(f, dt_script, axis=1)
    return du_dt + f * du_dx - nu * d2u


def metrics_from_fields(name: str, fields: np.ndarray, gt: np.ndarray, off_anchor_mask: np.ndarray, nu: float = NU) -> dict:
    """Compute legacy/canonical residual metrics for one method on one field's samples.

    fields: (ns, nt, nx)
    gt: (nt, nx)
    off_anchor_mask: (nt,nx) bool True where unobserved/off-anchor, False on observed anchors.
    """
    f = np.asarray(fields, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    ns = f.shape[0]
    anchor_mask = ~off_anchor_mask

    # legacy
    leg = legacy_burgers_residual(f, nu=nu, dt_script=DT_SCRIPT, dx=DX)
    leg_mse = float(np.mean(leg ** 2))
    # legacy also report with physical dt for reference (whole domain)
    leg_phys = legacy_burgers_residual(f, nu=nu, dt_script=DT_PHYS, dx=DX)
    leg_phys_mse = float(np.mean(leg_phys ** 2))

    # canonical
    can = canonical_residual_fields(f, nu=nu, dt=DT_PHYS, dx=DX)
    res = can["res"]  # (ns, nt-2, nx)
    can_mse = float(np.mean(res ** 2))
    obs_int = anchor_mask[1:-1]
    unobs_int = off_anchor_mask[1:-1]
    can_obs_mse = float(np.mean(res[:, obs_int] ** 2))
    can_unobs_mse = float(np.mean(res[:, unobs_int] ** 2))

    # GT for masks/terms
    gcan = canonical_residual_fields(g[None], nu=nu, dt=DT_PHYS, dx=DX)
    g_u = gcan["u"][0]  # (nt-2,nx)
    # ground-truth |u_x| on interior
    g_ux = centered_diff_periodic_x(g_u, DX)
    abs_ux = np.abs(g_ux)
    thr90 = float(np.quantile(abs_ux, 0.90))
    thr80 = float(np.quantile(abs_ux, 0.80))
    thr50 = float(np.quantile(abs_ux, 0.50))
    top10 = abs_ux >= thr90
    top20 = abs_ux >= thr80
    bottom50 = abs_ux <= thr50
    mid20_80 = (~top20) & (~bottom50)

    def mask_stats(mask: np.ndarray) -> dict:
        m = mask[None, :, :]
        count = int(mask.sum())
        if count == 0:
            return {"count": 0, "frac": 0.0, "canonical_mse": None}
        return {
            "count": count,
            "frac": float(count / mask.size),
            "canonical_mse": float(np.mean(res[m.repeat(ns, axis=0)] ** 2)),
        }

    # derivative error terms (pred vs gt) on interior
    # Compare mean squared error of each term
    ut_err = can["u_t"] - gcan["u_t"]
    flux_err = can["dflux_dx"] - gcan["dflux_dx"]
    diff_err = can["diff_term"] - gcan["diff_term"]  # nu*lap difference
    # also residual itself components relative to GT residual
    res_err = res - gcan["res"]

    # contribution-style decomposition: E[(e_ut + e_flux - e_diff)^2]
    # report component MSEs and cross terms
    term_stats = {
        "mse_ut_err": float(np.mean(ut_err ** 2)),
        "mse_flux_err": float(np.mean(flux_err ** 2)),
        "mse_diff_err": float(np.mean(diff_err ** 2)),
        "mse_res_err": float(np.mean(res_err ** 2)),
        "mean_2_ut_flux": float(np.mean(2 * ut_err * flux_err)),
        "mean_2_ut_negdiff": float(np.mean(2 * ut_err * (-diff_err))),
        "mean_2_flux_negdiff": float(np.mean(2 * flux_err * (-diff_err))),
        # residual gap to GT residual on same mask: mean(res^2)-mean(res_gt^2)
        "canonical_gt_mse": float(np.mean(gcan["res"] ** 2)),
        "canonical_gap_vs_gt": float(np.mean(res ** 2) - np.mean(gcan["res"] ** 2)),
    }

    # per-mask residual and term errors
    region_masks = {
        "gt_abs_ux_top10": top10,
        "gt_abs_ux_top20": top20,
        "gt_abs_ux_mid20_80": mid20_80,
        "gt_abs_ux_bottom50": bottom50,
        "observed_anchor_interior": obs_int,
        "unobserved_interior": unobs_int,
    }
    region_stats = {}
    for rname, mask in region_masks.items():
        m = mask[None, :, :]
        n = int(mask.sum())
        if n == 0:
            region_stats[rname] = {"count": 0}
            continue
        sel = m.repeat(ns, axis=0)
        gsel = mask
        region_stats[rname] = {
            "count": n,
            "frac": float(n / mask.size),
            "canonical_mse": float(np.mean(res[sel] ** 2)),
            "canonical_gt_mse": float(np.mean(gcan["res"][0][gsel] ** 2)),
            "canonical_gap_vs_gt": float(np.mean(res[sel] ** 2) - np.mean(gcan["res"][0][gsel] ** 2)),
            "mse_ut_err": float(np.mean(ut_err[sel] ** 2)),
            "mse_flux_err": float(np.mean(flux_err[sel] ** 2)),
            "mse_diff_err": float(np.mean(diff_err[sel] ** 2)),
            "mse_res_err": float(np.mean(res_err[sel] ** 2)),
        }

    return {
        "name": name,
        "legacy_burg_script_mse_whole": leg_mse,
        "legacy_burg_phys_mse_whole": leg_phys_mse,
        "canonical_mse_interior": can_mse,
        "canonical_obs_mse_interior": can_obs_mse,
        "canonical_unobs_mse_interior": can_unobs_mse,
        "term_errors_global": term_stats,
        "regions": region_stats,
    }



# Sampling uses original attr02.sample_with_strategy (identical seeds/protocol).


def evaluate_method_samples(model, basis: dict, b_test: np.ndarray, strategy: str, device: str = DEVICE):
    mean = np.asarray(model["_mean"], dtype=np.float64)
    w_scale = np.asarray(model["_w_scale"], dtype=np.float64)
    m = model["model"]
    c_all, fp64_all, nfe, sec = attr02.sample_with_strategy(
        m, strategy, mean, w_scale, basis["H_pca"], b_test, n_test=N_TEST, field_batch=10, device=device
    )
    return c_all, fp64_all, nfe, sec


def load_mlp_model(ckpt_path: Path, device: str = DEVICE):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_v3_model("mlp", device)
    model.load_state_dict(ck["model"])
    model.eval()
    return {
        "model": model,
        "_mean": np.asarray(ck["mean"], dtype=np.float64),
        "_w_scale": np.asarray(ck["w_scale"], dtype=np.float64),
        "ckpt": str(ckpt_path),
        "ckpt_keys": sorted(list(ck.keys())),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "tau": float(ck.get("tau", TAU)),
    }


def aggregate_method(name: str, c_all: np.ndarray, fp64_all: np.ndarray, basis: dict, u_test: np.ndarray,
                     b_test: np.ndarray, off_anchor_mask: np.ndarray) -> dict:
    # c_all: (n_test, nsamp, dim)
    Phi = basis["Phi_orth"]
    Psi = basis["Psi_orth"]
    U = basis["U_pca"]
    H = basis["H_pca"]
    n_test, ns, _ = c_all.shape

    per_field = []
    # also collect arrays for bootstrap
    arr = {
        "legacy_burg_script_mse_whole": [],
        "legacy_burg_phys_mse_whole": [],
        "canonical_mse_interior": [],
        "canonical_obs_mse_interior": [],
        "canonical_unobs_mse_interior": [],
        "full_rel_mse": [],
        "off_anchor_rel_mse": [],
        "anchor_max_f32": [],
        "solve_max_fp64": [],
    }
    # region accumulators
    region_keys = None
    region_acc = {}

    for i in range(n_test):
        c_pca = c_all[i]  # (ns, dim)
        c_orth = (c_pca @ U.T).reshape(ns, KT, NX)
        # Equivalent to np.einsum("ti,nij,xj->ntx", Psi, c_orth, Phi) but much faster.
        fields = (Psi[None, :, :] @ c_orth) @ Phi.T  # (ns,nt,nx)
        gt = u_test[i]
        b = b_test[i]

        # field metrics (full/off-anchor/anchor residual in PCA space)
        diff2 = (fields - gt[None]) ** 2
        full_rel = float(np.mean(diff2) / np.mean(gt ** 2))
        off_rel = float(np.mean(diff2[:, off_anchor_mask]) / np.mean((gt[off_anchor_mask]) ** 2))
        anc_f32 = float(np.max(np.abs(c_pca.astype(np.float32).astype(np.float64) @ H.T - b[None]), axis=1).mean())

        fm = metrics_from_fields(name, fields, gt, off_anchor_mask, nu=NU)
        fm["full_rel_mse"] = full_rel
        fm["off_anchor_rel_mse"] = off_rel
        fm["anchor_max_f32"] = anc_f32
        fm["solve_max_fp64_mean_over_samples"] = float(fp64_all[i])
        per_field.append(fm)

        arr["legacy_burg_script_mse_whole"].append(fm["legacy_burg_script_mse_whole"])
        arr["legacy_burg_phys_mse_whole"].append(fm["legacy_burg_phys_mse_whole"])
        arr["canonical_mse_interior"].append(fm["canonical_mse_interior"])
        arr["canonical_obs_mse_interior"].append(fm["canonical_obs_mse_interior"])
        arr["canonical_unobs_mse_interior"].append(fm["canonical_unobs_mse_interior"])
        arr["full_rel_mse"].append(full_rel)
        arr["off_anchor_rel_mse"].append(off_rel)
        arr["anchor_max_f32"].append(anc_f32)
        arr["solve_max_fp64"].append(float(fp64_all[i]))

        if region_keys is None:
            region_keys = list(fm["regions"].keys())
            for rk in region_keys:
                region_acc[rk] = {k: [] for k in fm["regions"][rk].keys()}
        for rk in region_keys:
            for k, v in fm["regions"][rk].items():
                region_acc[rk][k].append(v)

    # summarize
    def stats(x):
        x = np.asarray(x, dtype=np.float64)
        return {
            "mean": float(np.mean(x)),
            "std": float(np.std(x)),
            "median": float(np.median(x)),
            "p10": float(np.quantile(x, 0.10)),
            "p90": float(np.quantile(x, 0.90)),
            "min": float(np.min(x)),
            "max": float(np.max(x)),
        }

    summary = {k: stats(v) for k, v in arr.items()}
    # region summary
    region_summary = {}
    for rk, vals in region_acc.items():
        region_summary[rk] = {}
        for k, v in vals.items():
            vv = np.asarray([x for x in v if x is not None], dtype=np.float64)
            if vv.size == 0:
                region_summary[rk][k] = None
            else:
                region_summary[rk][k] = stats(vv)

    # term errors aggregate
    term_keys = per_field[0]["term_errors_global"].keys()
    term_summary = {k: stats([pf["term_errors_global"][k] for pf in per_field]) for k in term_keys}

    return {
        "name": name,
        "n_test": n_test,
        "n_samples_per_field": ns,
        "summary": summary,
        "term_errors_global": term_summary,
        "regions": region_summary,
        "per_field": per_field,  # keep for bootstrap/diff; can be large but manageable
        "arrays": {k: [float(x) for x in v] for k, v in arr.items()},
    }


def evaluate_ground_truth(u_test: np.ndarray, off_anchor_mask: np.ndarray) -> dict:
    per_field = []
    arr = {
        "legacy_burg_script_mse_whole": [],
        "legacy_burg_phys_mse_whole": [],
        "canonical_mse_interior": [],
        "canonical_obs_mse_interior": [],
        "canonical_unobs_mse_interior": [],
    }
    region_keys = None
    region_acc = {}
    for i in range(len(u_test)):
        gt = u_test[i]
        # treat GT as single "sample"
        fields = gt[None]
        fm = metrics_from_fields("ground_truth", fields, gt, off_anchor_mask, nu=NU)
        per_field.append(fm)
        for k in arr.keys():
            arr[k].append(fm[k])
        if region_keys is None:
            region_keys = list(fm["regions"].keys())
            for rk in region_keys:
                region_acc[rk] = {k: [] for k in fm["regions"][rk].keys()}
        for rk in region_keys:
            for k, v in fm["regions"][rk].items():
                region_acc[rk][k].append(v)

    def stats(x):
        x = np.asarray(x, dtype=np.float64)
        return {"mean": float(np.mean(x)), "std": float(np.std(x)), "median": float(np.median(x)),
                "p10": float(np.quantile(x, 0.10)), "p90": float(np.quantile(x, 0.90)),
                "min": float(np.min(x)), "max": float(np.max(x))}

    region_summary = {}
    for rk, vals in region_acc.items():
        region_summary[rk] = {}
        for k, v in vals.items():
            vv = np.asarray([x for x in v if x is not None], dtype=np.float64)
            region_summary[rk][k] = None if vv.size == 0 else stats(vv)
    term_keys = per_field[0]["term_errors_global"].keys()
    term_summary = {k: stats([pf["term_errors_global"][k] for pf in per_field]) for k in term_keys}
    return {
        "name": "ground_truth",
        "n_test": len(u_test),
        "summary": {k: stats(v) for k, v in arr.items()},
        "term_errors_global": term_summary,
        "regions": region_summary,
        "arrays": {k: [float(x) for x in v] for k, v in arr.items()},
    }


def compact_per_field(per_field: list[dict]) -> list[dict]:
    # Keep only scalar metrics per field to control summary size.
    keep = [
        "legacy_burg_script_mse_whole", "legacy_burg_phys_mse_whole",
        "canonical_mse_interior", "canonical_obs_mse_interior", "canonical_unobs_mse_interior",
        "full_rel_mse", "off_anchor_rel_mse", "anchor_max_f32", "solve_max_fp64_mean_over_samples",
    ]
    out = []
    for pf in per_field:
        row = {k: pf.get(k) for k in keep}
        row["term_errors_global"] = pf.get("term_errors_global", {})
        # keep only key region metrics
        row["regions"] = {}
        for rk, rv in pf.get("regions", {}).items():
            row["regions"][rk] = {
                k: rv.get(k) for k in ("count", "frac", "canonical_mse", "canonical_gt_mse", "canonical_gap_vs_gt",
                                       "mse_ut_err", "mse_flux_err", "mse_diff_err", "mse_res_err")
            }
        out.append(row)
    return out


def main():
    t0 = time.time()
    if SUMMARY_PATH.exists():
        log(f"SUMMARY EXISTS already: {SUMMARY_PATH} (will overwrite only at end via tmp)")
    log("=== Burgers residual diagnosis (no training) ===")
    log(f"python={sys.executable}")
    log(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"cuda_device={torch.cuda.get_device_name(0)}")
    log(f"DATA_PATH={DATA_PATH} exists={DATA_PATH.exists()}")
    log(f"V3_MLP_CKPT={V3_MLP_CKPT} exists={V3_MLP_CKPT.exists()}")
    log(f"BS_MLP_CKPT={BS_MLP_CKPT} exists={BS_MLP_CKPT.exists()}")

    # Dependency / file checks
    missing = []
    for p in [DATA_PATH, V3_MLP_CKPT, BS_MLP_CKPT, V2_BASIS_NPZ]:
        if not Path(p).exists():
            missing.append(str(p))
    if missing:
        msg = "MISSING RUNTIME DEPENDENCIES/FILES: " + "; ".join(missing)
        log(msg)
        summary = {"status": "stopped_missing_dependency", "missing": missing, "elapsed_sec": time.time()-t0}
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")
        print(msg, file=sys.stderr)
        sys.exit(2)

    # Coordinates / HDF5 verification
    basis_v3 = load_basis_v3()
    t_idx = basis_v3["t_idx"]
    x_idx = basis_v3["x_idx"]
    u_test, b_test, x_coord, t_coord, h5_attrs = load_test_fields(N_TEST, t_idx, x_idx)
    coord_info = verify_coordinates(x_coord, t_coord)
    coord_info["h5_attrs"] = h5_attrs
    coord_info["tensor_shape_test_loaded"] = list(u_test.shape)
    coord_info["t_idx_first_last"] = [int(t_idx[0]), int(t_idx[-1]), int(len(t_idx))]
    coord_info["x_idx_first_last"] = [int(x_idx[0]), int(x_idx[-1]), int(len(x_idx))]
    log(f"Loaded test fields: {u_test.shape}")
    log(f"Coord check: t_coord_len={coord_info['t_coord_len']} duplicate_extra={coord_info['duplicate_extra_time_coordinate_present']} extra={coord_info['extra_time_coordinate_value']}")
    log(f"x_coord range [{coord_info['x_min']}, {coord_info['x_max']}] dt_mean={coord_info['t_dt_mean']}")

    off_anchor_mask = make_off_anchor_mask(t_idx, x_idx)  # True=unobserved/off-anchor, False=observed anchor

    # Verify v3 basis identity
    v3_ident = verify_basis_identity(basis_v3, t_idx, x_idx)
    log(f"V3 basis identity: rank={v3_ident['rank_H']} cond={v3_ident['cond_H']:.4f} max|Hc-anchor|={v3_ident['max_abs_Hc_minus_anchor_sample0']:.3e}")

    # Build/reconstruct B-spline basis (train-only PCA, deterministic) using original attr02.
    log("Building adaptive tensor B-spline basis via original attr02 (train-only PCA)...")
    bs_basis = attr02.build_adaptive_tensor_bspline_basis(
        t_idx, x_idx, lambda P, T: project_train_9000(P, T, t_idx, x_idx)
    )
    # normalize names/keys
    bs_basis = {k: (np.ascontiguousarray(v) if isinstance(v, np.ndarray) else v) for k, v in bs_basis.items()}
    bs_ident = verify_basis_identity(bs_basis, t_idx, x_idx)
    log(f"B-spline basis identity: rank={bs_ident['rank_H']} cond={bs_ident['cond_H']:.4f} max|Hc-anchor|={bs_ident['max_abs_Hc_minus_anchor_sample0']:.3e}")

    # Skip second rebuild: prior log already verified identity/parity exactly.
    bs_recon = {"skipped_second_rebuild": True, "reason": "prior log verified identity/parity exactly"}
    log("B-spline rebuild parity: skipped (prior log already verified identity/parity exactly)")

    # Load models
    log("Loading MLP checkpoints...")
    sob_model = load_mlp_model(V3_MLP_CKPT, DEVICE)
    bs_model = load_mlp_model(BS_MLP_CKPT, DEVICE)
    log(f"Loaded sobolev MLP: params={sob_model['n_params']} tau={sob_model['tau']}")
    log(f"Loaded bspline MLP: params={bs_model['n_params']} tau={bs_model['tau']}")

    # Evaluate ground truth
    log("Evaluating ground truth residuals...")
    gt_res = evaluate_ground_truth(u_test, off_anchor_mask)
    gt_canon_mean = float(gt_res["summary"]["canonical_mse_interior"]["mean"])
    gt_canon_expected = 0.45729
    gt_canon_abs_diff = abs(gt_canon_mean - gt_canon_expected)
    gt_canon_pass = gt_canon_abs_diff <= 0.02
    log(f"GT canonical interior MSE={gt_canon_mean:.6f} (expected ~{gt_canon_expected:.5f}, abs_diff={gt_canon_abs_diff:.6f}, pass={gt_canon_pass}) legacy_script={gt_res['summary']['legacy_burg_script_mse_whole']['mean']:.6f}")

    results = {}
    method_specs = [
        ("sobolev_mlp_stepwise_qr", sob_model, basis_v3, "stepwise_qr"),
        ("sobolev_mlp_zero_prior", sob_model, basis_v3, "zero_prior"),
        ("bspline_mlp_stepwise_qr", bs_model, bs_basis, "stepwise_qr"),
        ("bspline_mlp_zero_prior", bs_model, bs_basis, "zero_prior"),
    ]

    # Also compute legacy parity using the source's own metric function for stepwise_qr methods
    legacy_parity = {}
    for name, model, basis, strategy in method_specs:
        log(f"Sampling {name} ...")
        c_all, fp64_all, nfe, sec = evaluate_method_samples(model, basis, b_test, strategy=strategy, device=DEVICE)
        log(f"  sampled {name}: nfe={nfe} sec={sec:.2f}")
        # Source-style legacy metric (their eval_field_metrics_from_coeffs)
        pf_src = attr02.eval_field_metrics_from_coeffs(
            c_all, fp64_all, basis["Phi_orth"], basis["Psi_orth"], basis["U_pca"], basis["H_pca"], u_test, b_test, off_anchor_mask, device=DEVICE
        )
        legacy_pack = attr02.pack_summary(pf_src, nfe, sec)
        legacy_parity[name] = {
            "source_pack_test500": legacy_pack["test500"],
            "source_pack_test100": legacy_pack["test100"],
            "nfe": nfe,
            "sample_elapsed_sec_500": sec,
        }
        log(f"  source-legacy burg_script test500 = {legacy_pack['test500']['burg_script']:.6f} (expected for stepwise_qr sob/bs 24.83437/17.26785)")

        log(f"  computing canonical diagnostics for {name} ...")
        agg = aggregate_method(name, c_all, fp64_all, basis, u_test, b_test, off_anchor_mask)
        # attach source legacy
        agg["source_legacy_eval"] = legacy_pack
        # drop per-field bulk from top-level later? keep compact
        results[name] = agg
        log(f"  {name}: canonical={agg['summary']['canonical_mse_interior']['mean']:.6f} unobs={agg['summary']['canonical_unobs_mse_interior']['mean']:.6f} legacy_script={agg['summary']['legacy_burg_script_mse_whole']['mean']:.6f}")

    # Paired bootstraps (sobolev - bspline) on stepwise and zero prior
    boot = {}
    def arr(name, key):
        return np.asarray(results[name]["arrays"][key], dtype=np.float64)
    for strat in ["stepwise_qr", "zero_prior"]:
        a = f"sobolev_mlp_{strat}"
        b = f"bspline_mlp_{strat}"
        boot[f"sobolev_minus_bspline_{strat}"] = {
            metric: paired_bootstrap(arr(a, metric), arr(b, metric), n_boot=BOOT, seed=2027)
            for metric in [
                "legacy_burg_script_mse_whole", "legacy_burg_phys_mse_whole",
                "canonical_mse_interior", "canonical_obs_mse_interior", "canonical_unobs_mse_interior",
                "full_rel_mse", "off_anchor_rel_mse",
            ]
        }
    # also stepwise vs zero prior within basis
    for base in ["sobolev", "bspline"]:
        a = f"{base}_mlp_stepwise_qr"; b = f"{base}_mlp_zero_prior"
        boot[f"{base}_stepwise_minus_zero_prior"] = {
            metric: paired_bootstrap(arr(a, metric), arr(b, metric), n_boot=BOOT, seed=2027)
            for metric in ["canonical_mse_interior", "canonical_unobs_mse_interior", "legacy_burg_script_mse_whole", "full_rel_mse"]
        }

    # Legacy parity checks
    parity_checks = {}
    for name, expected in EXPECTED_LEGACY.items():
        # name maps
        if name.startswith("sobolev"):
            got = legacy_parity["sobolev_mlp_stepwise_qr"]["source_pack_test500"]["burg_script"]
        else:
            got = legacy_parity["bspline_mlp_stepwise_qr"]["source_pack_test500"]["burg_script"]
        parity_checks[name] = {
            "expected": expected,
            "got": got,
            "abs_diff": abs(got-expected),
            "pass_tol_1e-4": abs(got-expected) < 1e-4,
        }
    log("Parity checks: " + json.dumps(parity_checks))

    # Build compact results for JSON (remove per_field arrays from top-level duplication but keep compact)
    compact_results = {}
    for k, v in results.items():
        vv = dict(v)
        vv["per_field_compact"] = compact_per_field(v["per_field"])
        del vv["per_field"]
        # arrays are useful; keep
        compact_results[k] = vv

    summary = {
        "status": "ok",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "config": {
            "seed": SEED,
            "n_test": N_TEST,
            "nsamp": NSAMP,
            "nfe": EULER_STEPS,
            "nu_metadata": NU,
            "nu_over_pi_canonical_diff_coeff": float(NU / math.pi),
            "dt_script_legacy": DT_SCRIPT,
            "dt_phys_canonical": DT_PHYS,
            "dx": DX,
            "device": DEVICE,
            "python": sys.executable,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "blas_env": {k: os.environ.get(k) for k in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"]},
        },
        "paths": {
            "data": str(DATA_PATH),
            "v3_mlp_ckpt": str(V3_MLP_CKPT),
            "bspline_mlp_ckpt": str(BS_MLP_CKPT),
            "v2_basis_npz": str(V2_BASIS_NPZ),
        },
        "coordinates": coord_info,
        "basis_identity": {"sobolev_v3": v3_ident, "bspline_adaptive": bs_ident},
        "bspline_rebuild_parity": bs_recon,
        "ground_truth_canonical_check": {
            "expected_mean_mse": gt_canon_expected,
            "actual_mean_mse": gt_canon_mean,
            "abs_diff": gt_canon_abs_diff,
            "pass_tol_0_02": gt_canon_pass,
        },
        "ground_truth": {k: v for k, v in gt_res.items()},
        "methods": compact_results,
        "paired_bootstraps": boot,
        "legacy_parity_checks": parity_checks,
        "notes": [
            "No training performed. Existing MLP checkpoints loaded only.",
            "Sampling uses identical seed protocol as source: per-field Generator(device).manual_seed(SEED_EVAL_OFFSET + field_index), NSAMP=20 draws.",
            "Canonical residual = u_t + d_x(u^2/2) - (nu/pi)*u_xx with periodic centered spatial differences and physical dt=0.01 via np.gradient; evaluated on interior time indices 1..NT-2 only. This uses PDEBench Burgers Appendix D.3 / simulator convention nu/pi.",
            "Legacy residual is unchanged from source: np.gradient over whole domain with DT_SCRIPT=1/201 and nu (not nu/pi), matching legacy script metric for parity.",
            "This is an explicitly stated consistent diagnostic residual, not claiming exact PDEBench solver residual.",
            "Local HDF5 metadata stores Nu=0.01; canonical PDE residual uses diff_coeff = nu/pi = 0.01/pi.",
            "t-coordinate has 202 entries for 201 tensor steps (duplicate/extra final coordinate at 2.01); tensor uses first 201 steps. Canonical residual uses tensor time axis with physical dt=0.01.",
            "off_anchor_mask is True on unobserved/off-anchor nodes and False on observed anchors (same convention as source off_mask).",
        ],
        "elapsed_sec": time.time() - t0,
    }

    tmp = SUMMARY_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(SUMMARY_PATH)
    log(f"Saved summary: {SUMMARY_PATH}")
    log(f"TOTAL elapsed {time.time()-t0:.1f}s")
    # Print compact human-readable report
    print("\n=== REPORT ===")
    print(json.dumps({
        "parity": parity_checks,
        "gt_canonical": gt_res["summary"]["canonical_mse_interior"]["mean"],
        "sob_step_canonical": results["sobolev_mlp_stepwise_qr"]["summary"]["canonical_mse_interior"]["mean"],
        "bs_step_canonical": results["bspline_mlp_stepwise_qr"]["summary"]["canonical_mse_interior"]["mean"],
        "sob_step_unobs": results["sobolev_mlp_stepwise_qr"]["summary"]["canonical_unobs_mse_interior"]["mean"],
        "bs_step_unobs": results["bspline_mlp_stepwise_qr"]["summary"]["canonical_unobs_mse_interior"]["mean"],
        "sob_zp_canonical": results["sobolev_mlp_zero_prior"]["summary"]["canonical_mse_interior"]["mean"],
        "bs_zp_canonical": results["bspline_mlp_zero_prior"]["summary"]["canonical_unobs_mse_interior"]["mean"],
    }, indent=2))


if __name__ == "__main__":
    main()

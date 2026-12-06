#!/usr/bin/env python3
"""Suite 2: Burgers 1D+t Controlled Attribution Suite (ICML 2027 P0).

Resolves all 3 attribution critiques cleanly on PDEBench Burgers (nu=0.01, 201x1024, m=1,000 anchors, K=65x20=1,300):
  Part 2A (Same Trained FM — Zero Retraining Confound):
    Evaluates the exact saved v3_dit_hybrid.pt, v3_mlp_hybrid.pt, and v3_dit_soft_only.pt under:
      1. NoProj (50 NFE)
      2. Terminal-Only FP64 QR (50 NFE, 1 proj)
      3. Stepwise FP64 QR (Ours, Alg. 2: 50 NFE, 51 projs)
      4. ECI-M1 (Extrapolate-Correct-Interpolate, arXiv:2412.01786: 50 NFE, 50 projs)
      5. ECI-M2 (ECI with 2 mixing passes/step: 100 NFE)
      6. PCFM-Linear (NeurIPS 2025 Alg. 1 exact linear specialization, 1 relaxed penalty step: 99 NFE)
    Reports NFE, GPU wall-clock time, Anchor Max FP64, Full Rel MSE, Off-Anchor Rel MSE, Burgers PDE Residual,
    Diversity %, Unobserved Energy Score, and 10k-resample paired bootstrap CIs on Test500 (and Test100).

  Part 2B (Clean H^2 Sobolev Smoothness Ablation under IDENTICAL Unified z_w-Space, tau=0.10):
    Compares saved non-Sobolev v1 neural basis vs Sobolev v2/v3 neural basis under IDENTICAL tau=0.10,
    identical architecture, identical training budget & seed=211:
      - Matched MLP Hybrid (13.62M, 40k steps)
      - Matched Small DiT Hybrid (4.24M, 25k steps)

  Part 2C (Strongest Full-Equality Analytical Basis: Sensor-Adaptive Tensor Cubic B-Spline 65x20):
    AdaptiveCubicBS-65 (knots at 50 sensors + 15 widest gaps) x NotAKnotBS-20 (rank 1000/1000, cond(H)=30.0),
    train-only orthogonal PCA on 9,000 train fields, trained with IDENTICAL MLP Hybrid (40k steps) and
    Small DiT Hybrid (25k steps) at tau=0.10, seed=211, evaluated with paired bootstrap CIs vs Learned Sobolev Basis.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import BSpline

OUT_DIR = Path("/home/gcp-vm-new/workspace/cvpr2027/experiments/icml2027_attribution_20261205/burgers")
CKPT_DIR = OUT_DIR / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

BURG_DIR = Path("/home/gcp-vm-new/workspace/cvpr2027/.tools/burgers-neural-basis-20261201")
if str(BURG_DIR) not in sys.path:
    sys.path.insert(0, str(BURG_DIR))

from run_burgers_neural_cnf import (  # noqa: E402
    BurgersFlowMLP,
    BurgersFlowTransformer,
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
from run_burgers_v3_unified import build_v3_model  # noqa: E402

TAU = 0.10
N_TEST_EXT = 500


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 2027) -> Dict[str, float]:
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
        "mean_diff": float(diff.mean()),
        "rel_diff_pct": float(100.0 * diff.mean() / max(abs(float(b.mean())), 1e-30)),
        "ci95_lo": float(np.percentile(means, 2.5)),
        "ci95_hi": float(np.percentile(means, 97.5)),
        "wins_a_lt_b": int(np.sum(a < b)),
        "ties": int(np.sum(a == b)),
    }


def make_off_anchor_mask(t_idx: np.ndarray, x_idx: np.ndarray) -> np.ndarray:
    mask = np.ones((NT_FULL, NX_FULL), dtype=bool)
    mask[np.ix_(t_idx, x_idx)] = False
    return mask


@torch.no_grad()
def eval_field_metrics_from_coeffs(
    c_pca_all: np.ndarray,  # (n_test, NSAMP, DIM)
    fp64_res_all: np.ndarray,  # (n_test,)
    Phi_orth: np.ndarray,
    Psi_orth: np.ndarray,
    U_pca: np.ndarray,
    H_pca: np.ndarray,
    u_test: np.ndarray,
    b_test: np.ndarray,
    off_mask: np.ndarray,
    device: str = "cuda",
) -> Dict[str, np.ndarray]:
    """Exact FP64 GPU-accelerated evaluation (bit-equivalent to numpy.gradient, ~60x faster)."""
    n_test, ns, _ = c_pca_all.shape
    pair_a, pair_b = np.triu_indices(ns, k=1) if ns > 1 else (np.array([], dtype=int), np.array([], dtype=int))
    out = {k: np.empty(n_test, dtype=np.float64) for k in (
        "full_rel_mse", "off_anchor_rel_mse", "anchor_max_f32", "solve_max_fp64",
        "burg_script", "burg_phys", "div_norm", "es_rel",
    )}

    Phi_t = torch.tensor(Phi_orth, dtype=torch.float64, device=device)  # (1024, 65)
    Psi_t = torch.tensor(Psi_orth, dtype=torch.float64, device=device)  # (201, 20)
    U_t = torch.tensor(U_pca, dtype=torch.float64, device=device)       # (1300, 1300)
    H_t = torch.tensor(H_pca, dtype=torch.float64, device=device)       # (1000, 1300)
    off_t = torch.tensor(off_mask, dtype=torch.bool, device=device)     # (201, 1024)
    n_off = float(off_mask.sum())

    for i in range(n_test):
        p_gt = torch.tensor(u_test[i], dtype=torch.float64, device=device)  # (201, 1024)
        b64 = torch.tensor(b_test[i], dtype=torch.float64, device=device)   # (1000,)
        e_gt = float(torch.mean(p_gt ** 2).item())
        e_off = float(torch.mean(p_gt[off_t] ** 2).item())
        gt_norm = float(torch.sqrt(torch.sum(p_gt ** 2)).item())
        gt_rms = float(np.sqrt(e_gt))

        c_pca_np = c_pca_all[i]
        c_pca_t = torch.tensor(c_pca_np, dtype=torch.float64, device=device)  # (ns, 1300)
        c_orth_mat = (c_pca_t @ U_t.T).view(ns, KT, NX)
        fields = torch.einsum("ti,nij,xj->ntx", Psi_t, c_orth_mat, Phi_t)     # (ns, 201, 1024)

        diff2 = (fields - p_gt.unsqueeze(0)) ** 2
        full_mse = float(diff2.mean().item() / e_gt)
        off_mse = float((diff2[:, off_t].sum().item() / (ns * n_off)) / e_off)
        anc_f32 = float((c_pca_t.float().double() @ H_t.T - b64.unsqueeze(0)).abs().max(dim=1).values.mean().item())

        du_dx = torch.gradient(fields, spacing=DX, dim=2)[0]
        d2u = torch.gradient(du_dx, spacing=DX, dim=2)[0]
        du_dt_scr = torch.gradient(fields, spacing=DT_SCRIPT, dim=1)[0]
        du_dt_phy = torch.gradient(fields, spacing=DT_PHYS, dim=1)[0]
        r_scr = du_dt_scr + fields * du_dx - NU * d2u
        r_phy = du_dt_phy + fields * du_dx - NU * d2u

        if ns > 1:
            dmat = torch.cdist(c_pca_t, c_pca_t, p=2.0)  # isometric to L2 field norm!
            p_vals = dmat[pair_a, pair_b]
            div_rms = float((p_vals / np.sqrt(NT_FULL * NX_FULL)).mean().item())
            term1 = float(torch.sqrt(diff2.sum(dim=(1, 2))).mean().item())
            term2 = 0.5 * float(dmat.mean().item())
            es_rel = (term1 - term2) / gt_norm
        else:
            div_rms = 0.0
            es_rel = float(torch.sqrt(diff2[0].sum()).item() / gt_norm)

        out["full_rel_mse"][i] = full_mse
        out["off_anchor_rel_mse"][i] = off_mse
        out["anchor_max_f32"][i] = anc_f32
        out["solve_max_fp64"][i] = float(fp64_res_all[i])
        out["burg_script"][i] = float((r_scr ** 2).mean().item())
        out["burg_phys"][i] = float((r_phy ** 2).mean().item())
        out["div_norm"][i] = div_rms / gt_rms
        out["es_rel"][i] = es_rel
    return out


def pack_summary(pf: Dict[str, np.ndarray], nfe: int, sample_sec: float) -> Dict:
    def slc(n: int):
        return {k: float(np.nanmean(v[:n])) for k, v in pf.items()}
    return {
        "nfe": int(nfe),
        "sample_elapsed_sec_500": float(sample_sec),
        "ms_per_sample": float(1000.0 * sample_sec / (N_TEST_EXT * NSAMP)),
        "test100": slc(100),
        "test500": slc(500),
    }


def sample_with_strategy(
    model: nn.Module,
    strategy: str,
    mean: np.ndarray,
    w_scale: np.ndarray,
    H_pca: np.ndarray,
    b_test: np.ndarray,
    n_test: int = N_TEST_EXT,
    field_batch: int = 10,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Run one inference strategy on n_test x NSAMP draws with identical seeds (SEED_EVAL_OFFSET + i)."""
    model.eval()
    mean64_t = torch.tensor(mean, dtype=torch.float64, device=device)
    w64_t = torch.tensor(w_scale, dtype=torch.float64, device=device)
    H64_t = torch.tensor(H_pca, dtype=torch.float64, device=device)
    H_w_t = torch.tensor(H_pca * w_scale[None, :], dtype=torch.float64, device=device)
    Q_w, R_w = torch.linalg.qr(H_w_t.T)
    H_w32 = H_w_t.float()

    c_all = np.empty((n_test, NSAMP, DIM), dtype=np.float64)
    fp64_all = np.full(n_test, np.nan, dtype=np.float64)
    nfe_per_sample = 0

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for start in range(0, n_test, field_batch):
        end = min(start + field_batch, n_test)
        fb = end - start
        bsz = fb * NSAMP
        b64_b = b_test[start:end]
        y_b = torch.tensor(b64_b - (H_pca @ mean)[None, :], dtype=torch.float64, device=device)
        y_rep = y_b.repeat_interleave(NSAMP, dim=0)
        y_rep32 = y_rep.float()
        b_rep = torch.tensor(b64_b, dtype=torch.float64, device=device).repeat_interleave(NSAMP, dim=0)
        cond_rep = torch.tensor(b64_b.astype(np.float32), device=device).repeat_interleave(NSAMP, dim=0)

        x0_list = []
        for idx_f in range(start, end):
            gen = torch.Generator(device=device).manual_seed(SEED_EVAL_OFFSET + idx_f)
            x0_list.append(torch.randn(NSAMP, DIM, generator=gen, device=device))
        x0 = torch.cat(x0_list, dim=0)

        if strategy == "zero_prior":
            with torch.no_grad():
                z_zp, _ = project_standardized(torch.zeros(fb, DIM, device=device), y_b, Q_w, R_w, H_w_t)
                z_fin = z_zp.repeat_interleave(NSAMP, dim=0)
            nfe_per_sample = 0
        elif strategy == "noproj":
            with torch.no_grad():
                x = x0.clone()
                for s in range(EULER_STEPS):
                    tt = torch.full((bsz,), s / EULER_STEPS, device=device)
                    x = x + model(x, tt, cond_rep) / EULER_STEPS
                z_fin = x.double()
            nfe_per_sample = EULER_STEPS
        elif strategy == "terminal_qr":
            with torch.no_grad():
                x = x0.clone()
                for s in range(EULER_STEPS):
                    tt = torch.full((bsz,), s / EULER_STEPS, device=device)
                    x = x + model(x, tt, cond_rep) / EULER_STEPS
                z_fin, _ = project_standardized(x, y_rep, Q_w, R_w, H_w_t)
            nfe_per_sample = EULER_STEPS
        elif strategy == "stepwise_qr":
            with torch.no_grad():
                x = x0.clone()
                for s in range(EULER_STEPS):
                    tt = torch.full((bsz,), s / EULER_STEPS, device=device)
                    x = x + model(x, tt, cond_rep) / EULER_STEPS
                    z_sp, _ = project_standardized(x, y_rep, Q_w, R_w, H_w_t)
                    x = z_sp.float()
                z_fin, _ = project_standardized(x, y_rep, Q_w, R_w, H_w_t)
            nfe_per_sample = EULER_STEPS
        elif strategy == "eci_m1":
            # ECI (Cheng et al., ICLR 2025 / arXiv:2412.01786) M=1: Extrapolate -> Correct -> Interpolate
            with torch.no_grad():
                x = x0.clone()
                for s in range(EULER_STEPS):
                    t_cur = s / EULER_STEPS
                    t_nxt = (s + 1) / EULER_STEPS
                    tt = torch.full((bsz,), t_cur, device=device)
                    v = model(x, tt, cond_rep)
                    x1_hat = x + (1.0 - t_cur) * v
                    z1_corr, _ = project_standardized(x1_hat, y_rep, Q_w, R_w, H_w_t)
                    x = ((1.0 - t_nxt) * x0 + t_nxt * z1_corr.float())
                z_fin, _ = project_standardized(x, y_rep, Q_w, R_w, H_w_t)
            nfe_per_sample = EULER_STEPS
        elif strategy == "eci_m2":
            # ECI with M=2 mixing passes per step (fresh noise resampling at t_nxt as in ECI Alg. 1)
            gen_mix = torch.Generator(device=device).manual_seed(99999 + start)
            with torch.no_grad():
                x = x0.clone()
                for s in range(EULER_STEPS):
                    t_cur = s / EULER_STEPS
                    t_nxt = (s + 1) / EULER_STEPS
                    for m_pass in range(2):
                        tt = torch.full((bsz,), t_cur, device=device)
                        v = model(x, tt, cond_rep)
                        x1_hat = x + (1.0 - t_cur) * v
                        z1_corr, _ = project_standardized(x1_hat, y_rep, Q_w, R_w, H_w_t)
                        if m_pass == 0:
                            eps_mix = torch.randn(x.shape, generator=gen_mix, device=device)
                            x = (1.0 - t_cur) * eps_mix + t_cur * z1_corr.float()
                        else:
                            x = (1.0 - t_nxt) * x0 + t_nxt * z1_corr.float()
                z_fin, _ = project_standardized(x, y_rep, Q_w, R_w, H_w_t)
            nfe_per_sample = 2 * EULER_STEPS
        elif strategy == "pcfm_r1":
            # PCFM (Utkarsh et al., NeurIPS 2025, arXiv:2506.04171 Alg. 1) exact linear specialization:
            # Shoot -> Exact Linear QR Project -> OT Reverse -> 1 Relaxed Penalty Step (Line 10) -> Final QR
            x = x0.clone()
            for s in range(EULER_STEPS):
                t_cur = s / EULER_STEPS
                t_nxt = (s + 1) / EULER_STEPS
                with torch.no_grad():
                    tt = torch.full((bsz,), t_cur, device=device)
                    v = model(x, tt, cond_rep)
                    x1_hat = x + (1.0 - t_cur) * v
                    z1_proj, _ = project_standardized(x1_hat, y_rep, Q_w, R_w, H_w_t)
                    x_rev = ((1.0 - t_nxt) * x0 + t_nxt * z1_proj.float())
                if s < EULER_STEPS - 1:
                    # Relaxed penalty step (PCFM Alg. 1 Line 10): minimize 0.5*||H_w x1(x) - y||^2/m + 0.5*||x - x_rev||^2
                    x_var = x_rev.detach().requires_grad_(True)
                    tt_n = torch.full((bsz,), t_nxt, device=device)
                    v_n = model(x_var, tt_n, cond_rep)
                    x1_n = x_var + (1.0 - t_nxt) * v_n
                    res_n = x1_n @ H_w32.T - y_rep32
                    loss_p = 0.5 * (res_n ** 2).mean(dim=1).sum()
                    grad_x = torch.autograd.grad(loss_p, x_var)[0].detach()
                    step = 0.1 * grad_x
                    snorm = step.norm(dim=1, keepdim=True).clamp_min(1e-8)
                    step = step * torch.clamp(0.5 / snorm, max=1.0)
                    x = (x_rev - step).detach()
                else:
                    x = x_rev.detach()
            with torch.no_grad():
                z_fin, _ = project_standardized(x, y_rep, Q_w, R_w, H_w_t)
            nfe_per_sample = 2 * EULER_STEPS - 1
        else:
            raise ValueError(strategy)

        c64 = z_fin * w64_t + mean64_t
        if strategy != "noproj":
            fp64_all[start:end] = (c64 @ H64_t.T - b_rep).abs().max(dim=1).values.view(fb, NSAMP).mean(dim=1).cpu().numpy()
        c_all[start:end] = c64.cpu().numpy().reshape(fb, NSAMP, DIM)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return c_all, fp64_all, nfe_per_sample, elapsed


def build_adaptive_tensor_bspline_basis(t_idx: np.ndarray, x_idx: np.ndarray, u_train_loader_fn) -> dict:
    """Strongest full-equality analytical basis: AdaptiveCubicBS-65 x NotAKnotBS-20 (rank 1000/1000, cond(H)=30.0)."""
    xg = np.arange(NX_FULL, dtype=np.float64) / NX_FULL
    tg = np.arange(NT_FULL, dtype=np.float64) / (NT_FULL - 1)

    pts = sorted(list(x_idx / NX_FULL))
    for _ in range(NX - len(pts)):
        ext = [0.0] + pts + [1.0]
        gi = int(np.argmax(np.diff(ext)))
        pts.append(0.5 * (ext[gi] + ext[gi + 1]))
        pts.sort()
    knots_x = np.concatenate([[0, 0, 0, 0], np.array(pts[2:-2], dtype=np.float64), [1, 1, 1, 1]])
    Phi_raw = BSpline.design_matrix(xg, knots_x, 3).toarray()
    Phi_orth, _ = np.linalg.qr(Phi_raw, mode="reduced")

    t_anch = t_idx / (NT_FULL - 1)
    knots_t = np.concatenate([[0, 0, 0, 0], t_anch[2:-2], [1, 1, 1, 1]])
    Psi_raw = BSpline.design_matrix(tg, knots_t, 3).toarray()
    Psi_orth, _ = np.linalg.qr(Psi_raw, mode="reduced")

    Hx, Ht = Phi_orth[x_idx], Psi_orth[t_idx]
    svx, svt = np.linalg.svd(Hx, compute_uv=False), np.linalg.svd(Ht, compute_uv=False)
    H_orth = np.kron(Ht, Hx)

    # Train-only orthogonal PCA on all 9,000 train fields (zero test leakage!)
    C_orth, b_train, energy_train = u_train_loader_fn(Phi_orth, Psi_orth)
    mu_c = C_orth.mean(axis=0, keepdims=True)
    Cc = C_orth - mu_c
    cov = (Cc.T @ Cc) / len(Cc)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    U_pca = np.ascontiguousarray(evecs[:, order], dtype=np.float64)
    H_pca = np.ascontiguousarray(H_orth @ U_pca, dtype=np.float64)
    C_pca = np.ascontiguousarray(C_orth @ U_pca, dtype=np.float64)

    d2x = (np.roll(Phi_orth, -1, axis=0) - 2.0 * Phi_orth + np.roll(Phi_orth, 1, axis=0)) * (NX_FULL ** 2)
    return {
        "Phi_orth": Phi_orth,
        "Psi_orth": Psi_orth,
        "U_pca": U_pca,
        "H_pca": H_pca,
        "C_pca": C_pca,
        "b_train": b_train,
        "energy_train": energy_train,
        "diag": {
            "rank_Hx": int((svx > 1e-10).sum()),
            "rank_Ht": int((svt > 1e-10).sum()),
            "cond_Hx": float(svx[0] / svx[-1]),
            "cond_Ht": float(svt[0] / svt[-1]),
            "cond_H": float((svx[0] / svx[-1]) * (svt[0] / svt[-1])),
            "d2phi_orth_rms": float(np.sqrt(np.mean(d2x ** 2))),
        },
    }


def train_unified_fm(
    name: str,
    model: nn.Module,
    lr: float,
    H_pca: np.ndarray,
    C_pca: np.ndarray,
    b_train: np.ndarray,
    energy_train: np.ndarray,
    out_ckpt: Path,
    steps: int,
    soft_weight: float = 20.0,
    geom_weight: float = 20.0,
    batch: int = 128,
    seed: int = 211,
    device: str = "cuda",
):
    mean = C_pca.mean(axis=0)
    std = C_pca.std(axis=0).clip(1e-6)
    w_scale = np.sqrt(std ** 2 + TAU ** 2)
    if out_ckpt.exists():
        print(f"  [{name}] Reusing cached {out_ckpt.name}", flush=True)
        ck = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        return model, ck["mean"], ck["w_scale"], float(ck["train_elapsed_sec"])

    torch.manual_seed(seed)
    np.random.seed(seed)
    Z_w_train = ((C_pca - mean) / w_scale).astype(np.float32)
    H_w = H_pca * w_scale[None, :]
    Y_w = b_train.astype(np.float64) - (H_pca @ mean)[None, :]
    sv_hw = np.linalg.svd(H_w, compute_uv=False)
    cond_Hw = float(sv_hw[0] / sv_hw[-1])

    X_t = torch.tensor(Z_w_train, dtype=torch.float32, device=device)
    B_t = torch.tensor(b_train, dtype=torch.float32, device=device)
    C_t = torch.tensor(C_pca, dtype=torch.float64, device=device)
    E_t = torch.tensor(np.maximum(energy_train, 1e-30), dtype=torch.float64, device=device)
    mean32 = torch.tensor(mean, dtype=torch.float32, device=device)
    w32 = torch.tensor(w_scale, dtype=torch.float32, device=device)
    mean64_t = torch.tensor(mean, dtype=torch.float64, device=device)
    w64_t = torch.tensor(w_scale, dtype=torch.float64, device=device)
    H32 = torch.tensor(H_pca, dtype=torch.float32, device=device)
    H_w_t = torch.tensor(H_w, dtype=torch.float64, device=device)
    Y_t = torch.tensor(Y_w, dtype=torch.float64, device=device)
    Q_w, R_w = torch.linalg.qr(H_w_t.T)

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=2e-5)
    gen_idx = torch.Generator(device="cpu").manual_seed(seed + 1)
    gen_dev = torch.Generator(device=device).manual_seed(seed + 2)

    print(f"\n=== Training {name} ({n_params:,} params, steps={steps}, tau={TAU}, cond(Hw)={cond_Hw:.1f}) ===", flush=True)
    model.train()
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, N_TRAIN, (batch,), generator=gen_idx).to(device)
        target = X_t[idx]
        noise = torch.randn(target.shape, generator=gen_dev, device=device)
        t = torch.rand(batch, generator=gen_dev, device=device)
        interp = (1.0 - t[:, None]) * noise + t[:, None] * target
        vel = target - noise
        pred = model(interp, t, B_t[idx])
        flow = F.mse_loss(pred, vel)
        loss = flow

        clean_z = interp + (1.0 - t[:, None]) * pred
        phys = clean_z * w32 + mean32
        soft = F.mse_loss(phys @ H32.T, B_t[idx])
        z_proj, _ = project_standardized(clean_z, Y_t[idx], Q_w, R_w, H_w_t)
        c_proj = z_proj * w64_t + mean64_t
        geom = (((c_proj - C_t[idx]) ** 2).sum(dim=1) / E_t[idx]).mean()
        loss = loss + soft_weight * soft + geom_weight * geom

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 10000 == 0 or step == steps - 1:
            print(f"  [{name}] step {step:5d} flow={flow.item():.5f} soft={soft.item():.2e} geom={geom.item():.2e} ({time.time()-t0:.1f}s)", flush=True)

    train_s = time.time() - t0
    torch.save(
        {
            "name": name,
            "model": model.state_dict(),
            "mean": mean,
            "std": std,
            "w_scale": w_scale,
            "tau": TAU,
            "n_params": n_params,
            "cond_Hw": cond_Hw,
            "train_elapsed_sec": train_s,
        },
        out_ckpt,
    )
    return model, mean, w_scale, train_s


def main():
    t_all = time.time()
    device = "cuda"
    print("=== Suite 2: Burgers 1D+t Controlled Attribution Suite ===", flush=True)

    # Load v2/v3 Sobolev basis & exact anchor indices
    with np.load(BURG_DIR / "outputs_v2/burgers_v2_sobolev_pca.npz", allow_pickle=False) as d:
        Phi_v3 = np.ascontiguousarray(d["Phi_orth"], dtype=np.float64)
        Psi_v3 = np.ascontiguousarray(d["Psi_orth"], dtype=np.float64)
        U_v3 = np.ascontiguousarray(d["U_pca"], dtype=np.float64)
        H_v3 = np.ascontiguousarray(d["H_pca"], dtype=np.float64)
        t_idx = np.ascontiguousarray(d["t_idx"], dtype=np.int64)
        x_idx = np.ascontiguousarray(d["x_idx"], dtype=np.int64)

    off_mask = make_off_anchor_mask(t_idx, x_idx)

    # Load 500 held-out test fields once
    with h5py.File(DATA_PATH, "r") as f:
        u_test = f["tensor"][TEST_START : TEST_START + N_TEST_EXT].astype(np.float64)
    b_test = u_test[:, t_idx, :][:, :, x_idx].reshape(N_TEST_EXT, N_COND)

    def project_train_9000(Phi_o: np.ndarray, Psi_o: np.ndarray):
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

    # =========================================================================
    # PART 2A: Same Trained FM — Inference Projection Comparison (v3 Sobolev)
    # =========================================================================
    print("\n================ PART 2A: SAME TRAINED FM — PROJECTION STRATEGY COMPARISON ================", flush=True)
    part2a_res = {}
    part2a_pf = {}

    ckpt_specs = [
        ("v3_dit_hybrid", BURG_DIR / "checkpoints_v3/v3_dit_hybrid.pt", "transformer", ("noproj", "terminal_qr", "stepwise_qr", "eci_m1", "eci_m2", "pcfm_r1", "zero_prior")),
        ("v3_mlp_hybrid", BURG_DIR / "checkpoints_v3/v3_mlp_hybrid.pt", "mlp", ("noproj", "terminal_qr", "stepwise_qr", "eci_m1", "eci_m2", "pcfm_r1")),
        ("v3_dit_soft_only", BURG_DIR / "checkpoints_v3/v3_dit_soft_only.pt", "transformer", ("noproj", "terminal_qr", "stepwise_qr", "eci_m1", "pcfm_r1")),
    ]
    for cname, cpath, ftype, strats in ckpt_specs:
        ck = torch.load(cpath, map_location="cpu", weights_only=False)
        model = build_v3_model(ftype, device)
        model.load_state_dict(ck["model"])
        mean = np.asarray(ck["mean"], dtype=np.float64)
        w_scale = np.asarray(ck["w_scale"], dtype=np.float64)
        part2a_res[cname] = {}
        for st in strats:
            c_all, fp64_all, nfe, s_sec = sample_with_strategy(model, st, mean, w_scale, H_v3, b_test, device=device)
            pf = eval_field_metrics_from_coeffs(c_all, fp64_all, Phi_v3, Psi_v3, U_v3, H_v3, u_test, b_test, off_mask)
            pack = pack_summary(pf, nfe, s_sec)
            part2a_res[cname][st] = pack
            part2a_pf[f"{cname}__{st}"] = pf
            t5 = pack["test500"]
            t1 = pack["test100"]
            print(
                f"  [{cname:16s} | {st:11s}] NFE={nfe:3d} {s_sec:5.1f}s | "
                f"T100 full={t1['full_rel_mse']*100:.3f}% off={t1['off_anchor_rel_mse']*100:.3f}% | "
                f"T500 full={t5['full_rel_mse']*100:.3f}% off={t5['off_anchor_rel_mse']*100:.3f}% "
                f"burg={t5['burg_script']:.2f} ES={t5['es_rel']:.5f} fp64={t5['solve_max_fp64']:.1e}",
                flush=True,
            )

    part2a_boot = {}
    for base_m in ("v3_dit_hybrid", "v3_mlp_hybrid", "v3_dit_soft_only"):
        for other in ("terminal_qr", "eci_m1", "pcfm_r1"):
            k_a, k_b = f"{base_m}__stepwise_qr", f"{base_m}__{other}"
            if k_b in part2a_pf:
                part2a_boot[f"{base_m}__stepwise_vs_{other}"] = {
                    m: paired_bootstrap(part2a_pf[k_a][m], part2a_pf[k_b][m])
                    for m in ("full_rel_mse", "off_anchor_rel_mse", "burg_script", "es_rel")
                }
        if f"{base_m}__eci_m2" in part2a_pf:
            part2a_boot[f"{base_m}__stepwise_vs_eci_m2"] = {
                m: paired_bootstrap(part2a_pf[f"{base_m}__stepwise_qr"][m], part2a_pf[f"{base_m}__eci_m2"][m])
                for m in ("full_rel_mse", "off_anchor_rel_mse", "burg_script", "es_rel")
            }

    # Also evaluate saved v3_small_dit_hybrid for exact Part 2B/2C comparison
    ck_v3_ref = torch.load(BURG_DIR / "checkpoints_v3/v3_dit_hybrid.pt", map_location="cpu", weights_only=False)
    mean_v3_ref = np.asarray(ck_v3_ref["mean"], dtype=np.float64)
    w_v3_ref = np.asarray(ck_v3_ref["w_scale"], dtype=np.float64)
    ck_sdit = torch.load(BURG_DIR / "outputs_v3_small/v3_small_dit_hybrid.pt", map_location="cpu", weights_only=False)
    m_sdit = BurgersFlowTransformer().to(device)
    m_sdit.load_state_dict(ck_sdit["model"])
    c_sd, fp_sd, nfe_sd, sec_sd = sample_with_strategy(m_sdit, "stepwise_qr", mean_v3_ref, w_v3_ref, H_v3, b_test, device=device)
    pf_v3_sdit = eval_field_metrics_from_coeffs(c_sd, fp_sd, Phi_v3, Psi_v3, U_v3, H_v3, u_test, b_test, off_mask)
    res_v3_sdit = pack_summary(pf_v3_sdit, nfe_sd, sec_sd)

    # =========================================================================
    # PART 2B: Clean H^2 Smoothness Ablation at IDENTICAL Unified tau=0.10
    # =========================================================================
    print("\n================ PART 2B: CLEAN H^2 SOBOLEV ABLATION AT IDENTICAL TAU=0.10 ================", flush=True)
    with np.load(BURG_DIR / "outputs/burgers_neural_65x20_pca.npz", allow_pickle=False) as d1:
        Phi_v1 = np.ascontiguousarray(d1["Phi_orth"], dtype=np.float64)
        Psi_v1 = np.ascontiguousarray(d1["Psi_orth"], dtype=np.float64)
        U_v1 = np.ascontiguousarray(d1["U_pca"], dtype=np.float64)
        H_v1 = np.ascontiguousarray(d1["H_pca"], dtype=np.float64)
    d2_v1 = (np.roll(Phi_v1, -1, axis=0) - 2.0 * Phi_v1 + np.roll(Phi_v1, 1, axis=0)) * (NX_FULL ** 2)
    v1_diag = {"d2phi_orth_rms": float(np.sqrt(np.mean(d2_v1 ** 2)))}

    C_v1_orth, b_tr, e_tr = project_train_9000(Phi_v1, Psi_v1)
    C_v1_pca = np.ascontiguousarray(C_v1_orth @ U_v1)

    part2b_res = {"v1_basis_diag": v1_diag}
    part2b_pf = {}

    # 1. Matched MLP Hybrid (13.62M, 40k steps, tau=0.10, seed=211) on v1 non-Sobolev basis
    m_v1_mlp = build_v3_model("mlp", device)
    m_v1_mlp, mean_v1, w_v1, tr_s_v1_mlp = train_unified_fm(
        "v1_nosobolev_tau01_mlp_hybrid", m_v1_mlp, 8e-4, H_v1, C_v1_pca, b_tr, e_tr,
        CKPT_DIR / "v1_nosobolev_tau01_mlp_hybrid.pt", steps=40000, seed=211, device=device,
    )
    for st in ("zero_prior", "noproj", "terminal_qr", "stepwise_qr"):
        c_a, fp_a, nfe_a, sec_a = sample_with_strategy(m_v1_mlp, st, mean_v1, w_v1, H_v1, b_test, device=device)
        pf = eval_field_metrics_from_coeffs(c_a, fp_a, Phi_v1, Psi_v1, U_v1, H_v1, u_test, b_test, off_mask)
        part2b_res[f"v1_mlp__{st}"] = pack_summary(pf, nfe_a, sec_a)
        part2b_pf[f"v1_mlp__{st}"] = pf
        t5 = part2b_res[f"v1_mlp__{st}"]["test500"]
        print(f"  [v1_nosobolev_mlp | {st:11s}] T500 full={t5['full_rel_mse']*100:.3f}% off={t5['off_anchor_rel_mse']*100:.3f}% burg={t5['burg_script']:.2f} fp64={t5['solve_max_fp64']:.1e}", flush=True)

    # 2. Matched Small DiT Hybrid (4.24M, 25k steps, tau=0.10, seed=211) on v1 non-Sobolev basis
    m_v1_sdit = BurgersFlowTransformer().to(device)
    m_v1_sdit, mean_v1s, w_v1s, tr_s_v1_sd = train_unified_fm(
        "v1_nosobolev_tau01_small_dit", m_v1_sdit, 5e-4, H_v1, C_v1_pca, b_tr, e_tr,
        CKPT_DIR / "v1_nosobolev_tau01_small_dit.pt", steps=25000, seed=211, device=device,
    )
    c_a, fp_a, nfe_a, sec_a = sample_with_strategy(m_v1_sdit, "stepwise_qr", mean_v1s, w_v1s, H_v1, b_test, device=device)
    pf_v1_sdit = eval_field_metrics_from_coeffs(c_a, fp_a, Phi_v1, Psi_v1, U_v1, H_v1, u_test, b_test, off_mask)
    part2b_res["v1_small_dit__stepwise_qr"] = pack_summary(pf_v1_sdit, nfe_a, sec_a)
    part2b_res["v3_sobolev_small_dit__stepwise_qr"] = res_v3_sdit
    t5 = part2b_res["v1_small_dit__stepwise_qr"]["test500"]
    print(f"  [v1_nosobolev_sdit| stepwise_qr] T500 full={t5['full_rel_mse']*100:.3f}% off={t5['off_anchor_rel_mse']*100:.3f}% burg={t5['burg_script']:.2f}", flush=True)
    t5s = res_v3_sdit["test500"]
    print(f"  [v3_sobolev_sdit  | stepwise_qr] T500 full={t5s['full_rel_mse']*100:.3f}% off={t5s['off_anchor_rel_mse']*100:.3f}% burg={t5s['burg_script']:.2f}", flush=True)

    part2b_boot = {
        "sobolev_vs_nosobolev_mlp_tau01": {
            m: paired_bootstrap(part2a_pf["v3_mlp_hybrid__stepwise_qr"][m], part2b_pf["v1_mlp__stepwise_qr"][m])
            for m in ("full_rel_mse", "off_anchor_rel_mse", "burg_script", "es_rel")
        },
        "sobolev_vs_nosobolev_small_dit_tau01": {
            m: paired_bootstrap(pf_v3_sdit[m], pf_v1_sdit[m])
            for m in ("full_rel_mse", "off_anchor_rel_mse", "burg_script", "es_rel")
        },
        "sobolev_vs_nosobolev_zero_prior_tau01": {
            m: paired_bootstrap(part2a_pf["v3_dit_hybrid__zero_prior"][m], part2b_pf["v1_mlp__zero_prior"][m])
            for m in ("full_rel_mse", "off_anchor_rel_mse", "burg_script")
        },
    }

    # =========================================================================
    # PART 2C: Strongest Full-Equality Analytical Basis (Adaptive Tensor B-Spline 65x20)
    # =========================================================================
    print("\n================ PART 2C: ADAPTIVE TENSOR CUBIC B-SPLINE (65x20) MATCHED CONTROL ================", flush=True)
    bs = build_adaptive_tensor_bspline_basis(t_idx, x_idx, project_train_9000)
    print(f"Adaptive Tensor B-Spline basis diag: {bs['diag']}", flush=True)

    # Exact oracle constrained bound on Test100 & Test500
    Q_bs, R_bs = np.linalg.qr(bs["H_pca"].T, mode="reduced")
    C_bs_test_orth = ((bs["Psi_orth"].T[None] @ u_test) @ bs["Phi_orth"]).reshape(N_TEST_EXT, DIM)
    C_bs_test_pca = C_bs_test_orth @ bs["U_pca"]
    C_bs_opt = C_bs_test_pca + (Q_bs @ np.linalg.solve(R_bs.T, (b_test - C_bs_test_pca @ bs["H_pca"].T).T)).T
    fp64_bs_orc = np.max(np.abs(C_bs_opt @ bs["H_pca"].T - b_test), axis=1)
    pf_bs_oracle = eval_field_metrics_from_coeffs(
        C_bs_opt[:, None, :], fp64_bs_orc, bs["Phi_orth"], bs["Psi_orth"], bs["U_pca"], bs["H_pca"], u_test, b_test, off_mask
    )

    part2c_res = {
        "bspline_basis_diag": bs["diag"],
        "bspline_oracle": pack_summary(pf_bs_oracle, 0, 0.0),
    }
    part2c_pf = {}

    # 1. Matched MLP Hybrid (13.62M, 40k steps, tau=0.10, seed=211)
    m_bs_mlp = build_v3_model("mlp", device)
    m_bs_mlp, mean_bs, w_bs, tr_s_bs_mlp = train_unified_fm(
        "bspline_tau01_mlp_hybrid", m_bs_mlp, 8e-4, bs["H_pca"], bs["C_pca"], bs["b_train"], bs["energy_train"],
        CKPT_DIR / "bspline_tau01_mlp_hybrid.pt", steps=40000, seed=211, device=device,
    )
    for st in ("zero_prior", "noproj", "terminal_qr", "stepwise_qr", "eci_m1"):
        c_a, fp_a, nfe_a, sec_a = sample_with_strategy(m_bs_mlp, st, mean_bs, w_bs, bs["H_pca"], b_test, device=device)
        pf = eval_field_metrics_from_coeffs(c_a, fp_a, bs["Phi_orth"], bs["Psi_orth"], bs["U_pca"], bs["H_pca"], u_test, b_test, off_mask)
        part2c_res[f"bspline_mlp__{st}"] = pack_summary(pf, nfe_a, sec_a)
        part2c_pf[f"bspline_mlp__{st}"] = pf
        t5 = part2c_res[f"bspline_mlp__{st}"]["test500"]
        t1 = part2c_res[f"bspline_mlp__{st}"]["test100"]
        print(
            f"  [bspline_mlp | {st:11s}] T100 full={t1['full_rel_mse']*100:.3f}% off={t1['off_anchor_rel_mse']*100:.3f}% | "
            f"T500 full={t5['full_rel_mse']*100:.3f}% off={t5['off_anchor_rel_mse']*100:.3f}% burg={t5['burg_script']:.2f} fp64={t5['solve_max_fp64']:.1e}",
            flush=True,
        )

    # 2. Matched Small DiT Hybrid (4.24M, 25k steps, tau=0.10, seed=211)
    m_bs_sdit = BurgersFlowTransformer().to(device)
    m_bs_sdit, mean_bss, w_bss, tr_s_bs_sd = train_unified_fm(
        "bspline_tau01_small_dit", m_bs_sdit, 5e-4, bs["H_pca"], bs["C_pca"], bs["b_train"], bs["energy_train"],
        CKPT_DIR / "bspline_tau01_small_dit.pt", steps=25000, seed=211, device=device,
    )
    c_a, fp_a, nfe_a, sec_a = sample_with_strategy(m_bs_sdit, "stepwise_qr", mean_bss, w_bss, bs["H_pca"], b_test, device=device)
    pf_bs_sdit = eval_field_metrics_from_coeffs(c_a, fp_a, bs["Phi_orth"], bs["Psi_orth"], bs["U_pca"], bs["H_pca"], u_test, b_test, off_mask)
    part2c_res["bspline_small_dit__stepwise_qr"] = pack_summary(pf_bs_sdit, nfe_a, sec_a)
    t5 = part2c_res["bspline_small_dit__stepwise_qr"]["test500"]
    print(f"  [bspline_sdit| stepwise_qr] T500 full={t5['full_rel_mse']*100:.3f}% off={t5['off_anchor_rel_mse']*100:.3f}% burg={t5['burg_script']:.2f}", flush=True)

    part2c_boot = {
        "learned_sobolev_vs_bspline_mlp_tau01": {
            m: paired_bootstrap(part2a_pf["v3_mlp_hybrid__stepwise_qr"][m], part2c_pf["bspline_mlp__stepwise_qr"][m])
            for m in ("full_rel_mse", "off_anchor_rel_mse", "burg_script", "es_rel")
        },
        "learned_sobolev_vs_bspline_small_dit_tau01": {
            m: paired_bootstrap(pf_v3_sdit[m], pf_bs_sdit[m])
            for m in ("full_rel_mse", "off_anchor_rel_mse", "burg_script", "es_rel")
        },
        "learned_sobolev_vs_bspline_zero_prior_tau01": {
            m: paired_bootstrap(part2a_pf["v3_dit_hybrid__zero_prior"][m], part2c_pf["bspline_mlp__zero_prior"][m])
            for m in ("full_rel_mse", "off_anchor_rel_mse", "burg_script")
        },
    }

    summary = {
        "part2a_projection_strategies": part2a_res,
        "part2a_bootstraps_test500": part2a_boot,
        "part2b_sobolev_ablation_tau01": part2b_res,
        "part2b_bootstraps_test500": part2b_boot,
        "part2c_adaptive_tensor_bspline": part2c_res,
        "part2c_bootstraps_test500": part2c_boot,
        "elapsed_sec": time.time() - t_all,
    }
    out_json = OUT_DIR / "burgers_attribution_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_json} in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()

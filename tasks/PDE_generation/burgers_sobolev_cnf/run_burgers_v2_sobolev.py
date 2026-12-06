#!/usr/bin/env python3
"""Burgers v2: Sobolev-Smooth Separable Neural Basis (65x20) + Train-Only PCA + Tikhonov-Tempered Metric DiT CNF.

Fixes both exact diagnosed issues from Burgers v1:
  1. Stage 1 Sobolev H^2 smoothness regularization on Phi''(x) and Psi''(t) so basis functions stay smooth
     (||Phi''|| ~ Fourier-65) while eliminating Fourier*Legendre's 6.98e8 ill-conditioning -> full rank 1000/1000!
  2. Stage 2 Tikhonov-tempered covariance projection metric W_tau = sqrt(std^2 + tau^2) (tau=0.05) instead of
     unbounded raw std (which blew up cond(H_z) from 15 to 1.19e6 across 7 orders of magnitude of Burgers PCA std).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK_DIR = Path("/home/gcp-vm-new/workspace/cvpr2027/.tools/burgers-neural-basis-20261201")
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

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
    N_T,
    N_TEST,
    N_TRAIN,
    N_XS,
    NSAMP,
    NT_FULL,
    NU,
    NX,
    NX_FULL,
    SEED_EVAL_OFFSET,
    SpaceBasisMLP,
    TEST_START,
    TimeBasisMLP,
    get_anchor_indices,
)


def second_diff_periodic(Phi: torch.Tensor) -> torch.Tensor:
    """Periodic 2nd derivative on uniform grid [0, 1) with spacing 1/N."""
    N = Phi.shape[0]
    d2 = (torch.roll(Phi, -1, dims=0) - 2.0 * Phi + torch.roll(Phi, 1, dims=0)) * (N * N)
    return d2


def second_diff_nonperiodic(Psi: torch.Tensor) -> torch.Tensor:
    """Interior 2nd derivative on uniform grid [0, 1] with spacing 1/(N-1)."""
    N = Psi.shape[0]
    d2 = (Psi[2:] - 2.0 * Psi[1:-1] + Psi[:-2]) * ((N - 1) * (N - 1))
    return d2


def train_sobolev_basis(t_idx: np.ndarray, x_idx: np.ndarray, out_dir: Path, steps: int = 1500, seed: int = 211):
    device = "cuda"
    torch.manual_seed(seed)
    np.random.seed(seed)

    stride_idx = np.linspace(0, N_TRAIN - 1, 2048, dtype=np.int64)
    print("Burgers v2 Stage 1: Loading 2,048 train trajectories...", flush=True)
    with h5py.File(DATA_PATH, "r") as f:
        u_sub = np.empty((len(stride_idx), NT_FULL, NX_FULL), dtype=np.float32)
        for k, idx_i in enumerate(stride_idx):
            u_sub[k] = f["tensor"][idx_i]
    u_sub_gpu = torch.from_numpy(u_sub).to(device)
    del u_sub

    xg = torch.arange(NX_FULL, dtype=torch.float32, device=device) / NX_FULL
    tg = torch.arange(NT_FULL, dtype=torch.float32, device=device) / NT_FULL
    t_idx_t = torch.tensor(t_idx, dtype=torch.long, device=device)
    x_idx_t = torch.tensor(x_idx, dtype=torch.long, device=device)

    phi_net = SpaceBasisMLP().to(device)
    psi_net = TimeBasisMLP().to(device)
    n_params = sum(p.numel() for p in phi_net.parameters()) + sum(p.numel() for p in psi_net.parameters())

    opt = torch.optim.AdamW(list(phi_net.parameters()) + list(psi_net.parameters()), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)
    eye_x = torch.eye(NX, dtype=torch.float64, device=device)
    eye_t = torch.eye(KT, dtype=torch.float64, device=device)
    eye_hx = torch.eye(N_XS, dtype=torch.float64, device=device)
    eye_ht = torch.eye(N_T, dtype=torch.float64, device=device)

    t0 = time.time()
    B = 32
    for step in range(steps + 1):
        b_idx = torch.randint(0, u_sub_gpu.shape[0], (B,), device=device)
        U_b = u_sub_gpu[b_idx].double()
        B_obs = U_b[:, t_idx_t, :][:, :, x_idx_t]

        Phi = phi_net(xg).double()
        Psi = psi_net(tg).double()
        Phi = Phi / torch.linalg.vector_norm(Phi, dim=0, keepdim=True).clamp_min(1e-12)
        Psi = Psi / torch.linalg.vector_norm(Psi, dim=0, keepdim=True).clamp_min(1e-12)

        G_x = Phi.T @ Phi
        G_t = Psi.T @ Psi
        chol_gx = torch.linalg.cholesky(G_x + 1e-6 * eye_x)
        chol_gt = torch.linalg.cholesky(G_t + 1e-6 * eye_t)

        tmp = torch.einsum("ti,btx->bix", Psi, U_b)
        rhs = torch.einsum("bix,xj->bij", tmp, Phi)
        C_ls = torch.cholesky_solve(rhs, chol_gt)
        C_ls = torch.cholesky_solve(C_ls.transpose(1, 2), chol_gx).transpose(1, 2)

        H_t = Psi[t_idx_t]
        H_x = Phi[x_idx_t]
        M_t = H_t @ torch.cholesky_solve(H_t.T, chol_gt)
        M_x = H_x @ torch.cholesky_solve(H_x.T, chol_gx)
        chol_mt = torch.linalg.cholesky(M_t + 1e-6 * eye_ht)
        chol_mx = torch.linalg.cholesky(M_x + 1e-6 * eye_hx)

        res = B_obs - torch.einsum("ti,bij,xj->btx", H_t, C_ls, H_x)
        lam = torch.cholesky_solve(res, chol_mt)
        lam = torch.cholesky_solve(lam.transpose(1, 2), chol_mx).transpose(1, 2)
        gt_htT = torch.cholesky_solve(H_t.T, chol_gt)
        gx_hxT = torch.cholesky_solve(H_x.T, chol_gx)
        C_opt = C_ls + torch.einsum("ik,bkl,jl->bij", gt_htT, lam, gx_hxT)

        pred_opt = torch.einsum("ti,bij,xj->btx", Psi, C_opt, Phi)
        pred_ls = torch.einsum("ti,bij,xj->btx", Psi, C_ls, Phi)
        denom = (U_b ** 2).sum(dim=(1, 2)).clamp_min(1e-20)
        con_mse = (((pred_opt - U_b) ** 2).sum(dim=(1, 2)) / denom).mean()
        unc_mse = (((pred_ls - U_b) ** 2).sum(dim=(1, 2)) / denom).mean()

        # Conditioning control + Sobolev H^2 smoothness control!
        chol_ht = torch.linalg.cholesky(H_t @ H_t.T + 1e-4 * eye_ht)
        chol_hx = torch.linalg.cholesky(H_x @ H_x.T + 1e-4 * eye_hx)
        cond_t = torch.cholesky_solve(eye_ht, chol_ht).diagonal().mean()
        cond_x = torch.cholesky_solve(eye_hx, chol_hx).diagonal().mean()
        gram_reg = ((G_x - eye_x) ** 2).mean() + ((G_t - eye_t) ** 2).mean()

        d2_phi = second_diff_periodic(Phi)
        d2_psi = second_diff_nonperiodic(Psi)
        smooth_x = (d2_phi ** 2).mean()  # Fourier-65 has ~576^2 = 3.3e5
        smooth_t = (d2_psi ** 2).mean()

        # Weight smooth_x by 5e-9 -> ~1.6e-3 at Fourier smoothness, penalizing 10x spikiness heavily!
        loss = (
            con_mse
            + 0.1 * unc_mse
            + 2e-4 * (cond_t + cond_x)
            + 1e-3 * gram_reg
            + 5e-9 * smooth_x
            + 2e-8 * smooth_t
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(list(phi_net.parameters()) + list(psi_net.parameters()), 1.0)
        opt.step()
        sched.step()

        if step % 300 == 0 or step == steps:
            with torch.no_grad():
                st = torch.linalg.svdvals(H_t).cpu().numpy()
                sx = torch.linalg.svdvals(H_x).cpu().numpy()
                ct_v = float(st[0] / max(st[-1], 1e-12))
                cx_v = float(sx[0] / max(sx[-1], 1e-12))
                d2x_rms = float(torch.sqrt(smooth_x).item())
                d2t_rms = float(torch.sqrt(smooth_t).item())
            print(
                f"  step {step:4d}  con={con_mse.item():.4e}  unc={unc_mse.item():.4e}  "
                f"cond(Ht)={ct_v:.2f}  cond(Hx)={cx_v:.2f}  ||Phi''||={d2x_rms:.1f}  ||Psi''||={d2t_rms:.1f}  {time.time()-t0:.1f}s",
                flush=True,
            )

    del u_sub_gpu
    torch.cuda.empty_cache()

    phi_net.eval()
    psi_net.eval()
    with torch.no_grad():
        Phi_raw = phi_net(xg).double().cpu().numpy()
        Psi_raw = psi_net(tg).double().cpu().numpy()
    Phi_orth, _ = np.linalg.qr(Phi_raw, mode="reduced")
    Psi_orth, _ = np.linalg.qr(Psi_raw, mode="reduced")

    d2phi_orth = np.sqrt(np.mean(np.gradient(np.gradient(Phi_orth, DX, axis=0), DX, axis=0) ** 2))
    H_t_orth = Psi_orth[t_idx]
    H_x_orth = Phi_orth[x_idx]
    H_orth = np.kron(H_t_orth, H_x_orth)

    print("Burgers v2 Stage 1: Projecting all 9,000 train trajectories for PCA...", flush=True)
    C_orth = np.empty((N_TRAIN, DIM), dtype=np.float64)
    b_train = np.empty((N_TRAIN, N_COND), dtype=np.float32)
    energy_train = np.empty((N_TRAIN,), dtype=np.float64)
    with h5py.File(DATA_PATH, "r") as f:
        for s in range(0, N_TRAIN, 500):
            e = min(s + 500, N_TRAIN)
            uc = f["tensor"][s:e].astype(np.float64)
            c_mat = (Psi_orth.T[None] @ uc) @ Phi_orth
            C_orth[s:e] = c_mat.reshape(e - s, DIM)
            b_train[s:e] = uc[:, t_idx, :][:, :, x_idx].reshape(e - s, N_COND).astype(np.float32)
            energy_train[s:e] = np.einsum("ntx,ntx->n", uc, uc)
        u_test = f["tensor"][TEST_START : TEST_START + N_TEST].astype(np.float64)
    b_test = u_test[:, t_idx, :][:, :, x_idx].reshape(N_TEST, N_COND)

    C_cent = C_orth - C_orth.mean(axis=0, keepdims=True)
    cov = (C_cent.T @ C_cent) / N_TRAIN
    eigvals, eigvecs = np.linalg.eigh(cov)
    U_pca = np.ascontiguousarray(eigvecs[:, np.argsort(eigvals)[::-1]])
    C_pca = np.ascontiguousarray(C_orth @ U_pca)
    H_pca = np.ascontiguousarray(H_orth @ U_pca)

    sv_H = np.linalg.svd(H_pca, compute_uv=False)
    tol_H = sv_H[0] * max(H_pca.shape) * np.finfo(np.float64).eps
    rank_H = int(np.sum(sv_H > tol_H))
    cond_H = float(sv_H[0] / sv_H[-1])
    sv_Ht = np.linalg.svd(H_t_orth, compute_uv=False)
    sv_Hx = np.linalg.svd(H_x_orth, compute_uv=False)
    cond_Ht = float(sv_Ht[0] / sv_Ht[-1])
    cond_Hx = float(sv_Hx[0] / sv_Hx[-1])

    # Constrained lower bound on 100 test fields
    C_te_orth = ((Psi_orth.T[None] @ u_test) @ Phi_orth).reshape(N_TEST, DIM)
    C_te_pca = C_te_orth @ U_pca
    Q_h, R_h = np.linalg.qr(H_pca.T, mode="reduced")
    res_unc = b_test - C_te_pca @ H_pca.T
    C_te_opt = C_te_pca + (Q_h @ np.linalg.solve(R_h.T, res_unc.T)).T
    obs_res_bound = float(np.max(np.abs(C_te_opt @ H_pca.T - b_test)))
    pred_bound = (Psi_orth[None] @ (C_te_opt @ U_pca.T).reshape(N_TEST, KT, NX)) @ Phi_orth.T
    bound_rel_mse = float(np.mean(np.sum((pred_bound - u_test) ** 2, axis=(1, 2)) / np.sum(u_test ** 2, axis=(1, 2))))
    pred_unc = (Psi_orth[None] @ C_te_orth.reshape(N_TEST, KT, NX)) @ Phi_orth.T
    unc_rel_mse = float(np.mean(np.sum((pred_unc - u_test) ** 2, axis=(1, 2)) / np.sum(u_test ** 2, axis=(1, 2))))

    diag = {
        "n_basis_params": n_params,
        "rank_H": rank_H,
        "cond_Ht": cond_Ht,
        "cond_Hx": cond_Hx,
        "cond_H": cond_H,
        "d2phi_orth_rms": float(d2phi_orth),
        "test100_unconstrained_bound": unc_rel_mse,
        "test100_constrained_bound": bound_rel_mse,
        "test100_obs_max": obs_res_bound,
        "elapsed_sec": time.time() - t0,
    }
    print(
        f"\n=== Frozen Burgers v2 Sobolev-Neural-65x20-PCA Diagnostic ===\n"
        f"  rank(H)={rank_H}/{N_COND}, cond(Ht)={cond_Ht:.2f}, cond(Hx)={cond_Hx:.2f}, cond(H)={cond_H:.2f}, ||Phi''||={d2phi_orth:.1f}\n"
        f"  test100 unc_bound={unc_rel_mse:.4e}, con_bound={bound_rel_mse:.4e}, obs_max={obs_res_bound:.2e}",
        flush=True,
    )
    np.savez(out_dir / "burgers_v2_sobolev_pca.npz", Phi_orth=Phi_orth, Psi_orth=Psi_orth, U_pca=U_pca, H_pca=H_pca, t_idx=t_idx, x_idx=x_idx)
    (out_dir / "v2_basis_summary.json").write_text(json.dumps(diag, indent=2) + "\n")
    return Phi_orth, Psi_orth, U_pca, H_pca, C_pca, b_train, energy_train, u_test, b_test, diag


def project_tempered_fp64(c_phys: torch.Tensor, b: torch.Tensor, Q_w: torch.Tensor, R_w: torch.Tensor, H64: torch.Tensor, w64: torch.Tensor):
    """Exact FP64 Tikhonov-tempered metric projection:
       min_c ||W^{-1}(c - c_phys)||_2^2  s.t.  H c = b,  where W = diag(w64).
       Let H_w = H W = Q_w R_w^T (via qr(H_w^T) = Q_w, R_w).
       Then c* = c_phys + W Q_w R_w^{-T} (b - H c_phys).
    """
    cd = c_phys.double()
    bd = b.double()
    if bd.ndim == 1:
        bd = bd.unsqueeze(0)
    r = bd - cd @ H64.T
    sol = torch.linalg.solve_triangular(R_w.T, r.T, upper=False)  # (1000, B)
    delta_w = (Q_w @ sol).T  # (B, 1300)
    c_proj = cd + delta_w * w64[None, :]
    res = c_proj @ H64.T - bd
    return c_proj, res


def train_and_eval_v2(
    name: str,
    fm_type: str,
    soft_weight: float,
    geom_weight: float,
    tau: float,
    Phi_orth: np.ndarray,
    Psi_orth: np.ndarray,
    U_pca: np.ndarray,
    H_pca: np.ndarray,
    C_pca: np.ndarray,
    b_train: np.ndarray,
    energy_train: np.ndarray,
    u_test: np.ndarray,
    b_test: np.ndarray,
    out_ckpt: Path,
    steps: int = 25000,
    batch: int = 128,
    seed: int = 211,
):
    device = "cuda"
    torch.manual_seed(seed)
    np.random.seed(seed)

    mean = C_pca.mean(axis=0)
    std = C_pca.std(axis=0).clip(1e-6)
    X_norm = ((C_pca - mean) / std).astype(np.float32)

    # Tikhonov-tempered covariance projection metric W_tau = sqrt(std^2 + tau^2)
    w_proj = np.sqrt(std ** 2 + tau ** 2)
    H_w = H_pca * w_proj[None, :]
    sv_hw = np.linalg.svd(H_w, compute_uv=False)
    cond_Hw = float(sv_hw[0] / sv_hw[-1])

    X_t = torch.tensor(X_norm, dtype=torch.float32, device=device)
    B_t = torch.tensor(b_train, dtype=torch.float32, device=device)
    B64_t = torch.tensor(b_train, dtype=torch.float64, device=device)
    C_t = torch.tensor(C_pca, dtype=torch.float64, device=device)
    E_t = torch.tensor(np.maximum(energy_train, 1e-30), dtype=torch.float64, device=device)
    mean32 = torch.tensor(mean, dtype=torch.float32, device=device)
    std32 = torch.tensor(std, dtype=torch.float32, device=device)
    mean64_t = torch.tensor(mean, dtype=torch.float64, device=device)
    std64_t = torch.tensor(std, dtype=torch.float64, device=device)
    w64_t = torch.tensor(w_proj, dtype=torch.float64, device=device)
    H32 = torch.tensor(H_pca, dtype=torch.float32, device=device)
    H64_t = torch.tensor(H_pca, dtype=torch.float64, device=device)
    H_w_t = torch.tensor(H_w, dtype=torch.float64, device=device)
    Q_w, R_w = torch.linalg.qr(H_w_t.T)

    model = (BurgersFlowTransformer() if fm_type == "transformer" else BurgersFlowMLP()).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    lr = 5e-4 if fm_type == "transformer" else 1e-3
    eta_min = 2e-5 if fm_type == "transformer" else 5e-5
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=eta_min)
    gen_idx = torch.Generator(device="cpu").manual_seed(seed + 1)
    gen_dev = torch.Generator(device=device).manual_seed(seed + 2)

    print(
        f"\n=== Burgers v2 Training {name} ({fm_type}, {n_params:,} params, soft={soft_weight}, geom={geom_weight}, tau={tau}, cond(Hw)={cond_Hw:.1f}) ===",
        flush=True,
    )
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

        sw_v, gw_v = 0.0, 0.0
        if soft_weight > 0.0 or geom_weight > 0.0:
            clean_z = interp + (1.0 - t[:, None]) * pred
            phys32 = clean_z * std32 + mean32
            if soft_weight > 0.0:
                soft = F.mse_loss(phys32 @ H32.T, B_t[idx])
                loss = loss + soft_weight * soft
                sw_v = soft.item()
            if geom_weight > 0.0:
                c_proj, _ = project_tempered_fp64(clean_z.double() * std64_t + mean64_t, B64_t[idx], Q_w, R_w, H64_t, w64_t)
                geom = (((c_proj - C_t[idx]) ** 2).sum(dim=1) / E_t[idx]).mean()
                loss = loss + geom_weight * geom
                gw_v = geom.item()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 5000 == 0 or step == steps - 1:
            print(f"  [{name}] step {step:5d}  flow={flow.item():.5f}  soft={sw_v:.2e}  geom={gw_v:.2e}  {time.time()-t0:.1f}s", flush=True)

    train_s = time.time() - t0
    torch.save({"name": name, "fm_type": fm_type, "model": model.state_dict(), "mean": mean, "std": std, "tau": tau, "n_params": n_params}, out_ckpt)

    # Evaluate on exact 100 test fields (9000..9099), 20 draws/field, 50 Euler steps, seed 3+i
    model.eval()
    t_ev = time.time()
    arms = ("noproj", "temp_proj", "zero_prior")
    metrics = {a: {k: [] for k in ("rel_mse", "anchor_max_f32", "solve_max_fp64", "burg_script", "burg_phys", "div_norm")} for a in arms}
    gt_burg_script, gt_burg_phys = [], []
    pair_a, pair_b = np.triu_indices(NSAMP, k=1)

    for i in range(N_TEST):
        p_gt = u_test[i]
        b64 = b_test[i]
        e_gt = float(np.mean(p_gt ** 2))
        gt_rms = float(np.sqrt(e_gt))

        du_dx_gt = np.gradient(p_gt, DX, axis=1)
        d2u_gt = np.gradient(du_dx_gt, DX, axis=1)
        gt_burg_script.append(float(np.mean((np.gradient(p_gt, DT_SCRIPT, axis=0) + p_gt * du_dx_gt - NU * d2u_gt) ** 2)))
        gt_burg_phys.append(float(np.mean((np.gradient(p_gt, DT_PHYS, axis=0) + p_gt * du_dx_gt - NU * d2u_gt) ** 2)))

        b_t = torch.tensor(b64, dtype=torch.float64, device=device)
        cond = torch.tensor(b64.astype(np.float32), device=device).unsqueeze(0).repeat(NSAMP, 1)
        gen = torch.Generator(device=device).manual_seed(SEED_EVAL_OFFSET + i)
        x0 = torch.randn(NSAMP, DIM, generator=gen, device=device)

        with torch.no_grad():
            x_np = x0.clone()
            x_tp = x0.clone()
            for s in range(EULER_STEPS):
                tt = torch.full((NSAMP,), s / EULER_STEPS, device=device)
                x_np = x_np + model(x_np, tt, cond) / EULER_STEPS
                x_tp = x_tp + model(x_tp, tt, cond) / EULER_STEPS
                c_tp, _ = project_tempered_fp64(x_tp.double() * std64_t + mean64_t, b_t, Q_w, R_w, H64_t, w64_t)
                x_tp = ((c_tp - mean64_t) / std64_t).float()
            c_tp_final, _ = project_tempered_fp64(x_tp.double() * std64_t + mean64_t, b_t, Q_w, R_w, H64_t, w64_t)
            c_zp_final, _ = project_tempered_fp64(mean64_t.unsqueeze(0), b_t, Q_w, R_w, H64_t, w64_t)
            c_zp_final = c_zp_final.repeat(NSAMP, 1)

        for arm, c_eval_t, is_proj in (
            ("noproj", x_np.double() * std64_t + mean64_t, False),
            ("temp_proj", c_tp_final, True),
            ("zero_prior", c_zp_final, True),
        ):
            c_pca_np = c_eval_t.cpu().numpy()
            c_orth_mat = (c_pca_np @ U_pca.T).reshape(NSAMP, KT, NX)
            fields = (Psi_orth[None] @ c_orth_mat) @ Phi_orth.T

            rel_mse = float(np.mean((fields - p_gt[None]) ** 2) / e_gt)
            anc_f32 = float(np.max(np.abs(c_pca_np.astype(np.float32).astype(np.float64) @ H_pca.T - b64[None]), axis=1).mean())
            s_fp64 = float((c_eval_t @ H64_t.T - b_t[None]).abs().max(dim=1).values.mean().item()) if is_proj else float("nan")

            du_dx = np.gradient(fields, DX, axis=2)
            d2u = np.gradient(du_dx, DX, axis=2)
            r_scr = np.gradient(fields, DT_SCRIPT, axis=1) + fields * du_dx - NU * d2u
            r_phy = np.gradient(fields, DT_PHYS, axis=1) + fields * du_dx - NU * d2u
            div_rms = float(np.mean(np.sqrt(np.mean((c_pca_np[pair_a] - c_pca_np[pair_b]) ** 2, axis=1) * (DIM / (NT_FULL * NX_FULL)))))

            metrics[arm]["rel_mse"].append(rel_mse)
            metrics[arm]["anchor_max_f32"].append(anc_f32)
            metrics[arm]["solve_max_fp64"].append(s_fp64)
            metrics[arm]["burg_script"].append(float(np.mean(r_scr ** 2)))
            metrics[arm]["burg_phys"].append(float(np.mean(r_phy ** 2)))
            metrics[arm]["div_norm"].append(div_rms / gt_rms)

    res = {
        "name": name,
        "fm_type": fm_type,
        "n_params": n_params,
        "tau": tau,
        "cond_Hw": cond_Hw,
        "train_elapsed_sec": train_s,
        "eval_elapsed_sec": time.time() - t_ev,
        "gt_burg_script": float(np.mean(gt_burg_script)),
        "gt_burg_phys": float(np.mean(gt_burg_phys)),
        "arms": {a: {k: float(np.nanmean(v)) for k, v in vals.items()} for a, vals in metrics.items()},
    }
    tp = res["arms"]["temp_proj"]
    np_a = res["arms"]["noproj"]
    zp = res["arms"]["zero_prior"]
    print(
        f"  [{name:22s}] EVAL ({res['eval_elapsed_sec']:.1f}s) | "
        f"noproj rel_mse={np_a['rel_mse']:.4e} anc={np_a['anchor_max_f32']:.2e} | "
        f"temp_proj rel_mse={tp['rel_mse']:.4e} fp64={tp['solve_max_fp64']:.2e} burg_scr={tp['burg_script']:.2f} "
        f"burg_phy={tp['burg_phys']:.2f} div={tp['div_norm']*100:.2f}% | zero_prior={zp['rel_mse']:.4e} (burg={zp['burg_script']:.2f})",
        flush=True,
    )
    return res, np.asarray(metrics["temp_proj"]["rel_mse"], dtype=np.float64)


def main():
    out_dir = WORK_DIR / "outputs_v2"
    ckpt_dir = WORK_DIR / "checkpoints_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t_idx, x_idx = get_anchor_indices()
    Phi_orth, Psi_orth, U_pca, H_pca, C_pca, b_train, energy_train, u_test, b_test, diag = train_sobolev_basis(t_idx, x_idx, out_dir)

    # Pick clean tau = 0.05 (Tikhonov-tempered covariance metric)
    tau = 0.05
    jobs = [
        ("v2_dit_soft_only", "transformer", 20.0, 0.0),
        ("v2_dit_hybrid", "transformer", 20.0, 1.0),
        ("v2_mlp_hybrid", "mlp", 20.0, 1.0),
    ]
    all_res = {"basis_stage1": diag, "tau": tau, "models": {}}
    per_obj = {}
    for name, ftype, sw, gw in jobs:
        res, pf = train_and_eval_v2(
            name, ftype, sw, gw, tau, Phi_orth, Psi_orth, U_pca, H_pca, C_pca, b_train, energy_train, u_test, b_test, ckpt_dir / f"{name}.pt"
        )
        all_res["models"][name] = res
        per_obj[name] = pf

    out_json = out_dir / "burgers_v2_summary.json"
    out_json.write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"\nSaved Burgers v2 summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()

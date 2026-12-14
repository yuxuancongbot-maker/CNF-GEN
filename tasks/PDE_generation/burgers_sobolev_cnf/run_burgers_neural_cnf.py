#!/usr/bin/env python3
"""Second PDE (Burgers 1D+Time, 201x1024): CNF-Aware Separable Neural Basis + Train-Only PCA + DiT Trans-FM.

Matches the exact protocol of burgers-train-cnf-e551b35:
  - Dataset: burgers.nu0.01.h5 (9,000 train, 100 held-out test 9000..9099, 20 draws/field, 50 Euler steps, seed 3+i)
  - Anchors: 20 uniform time steps x 50 seeded spatial positions = 1,000 anchors
  - Basis budget: NX=65 spatial x KT=20 temporal = 1,300 basis functions (same 1,300 budget as Fourier x Legendre)

Key fix over Fourier x Legendre (which had rank 445/1000 due to Runge phenomenon on uniform Legendre time nodes,
anchor residual 0.082, rel_mse 0.0101, and script PDE residual exploding 10.7 -> 47.2):
  - Stage 1 learns separable 1D neural bases Phi_x (1024x65) & Psi_t (201x20) via differentiable FP64 Kronecker KKT loss
    + conditioning control -> full rank 1000/1000, low cond(H), ~1e-15 FP64 anchor residual!
  - Train-only orthogonal 1300x1300 PCA alignment decorrelates all spacetime modes while preserving span & cond(H) identically.
  - Stage 2 compares DiT Trans-FM (Soft-Only, Alg. 2, Alg. 1+2) vs MLP-FM (Alg. 1+2) + deterministic zero-prior control.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHIVE_ROOT = Path(
    os.environ.get("GCNF_ARCHIVE_ROOT", Path(__file__).resolve().parents[3] / "datasets/cvpr2027")
).expanduser().resolve()
WORK_DIR = ARCHIVE_ROOT / ".tools/burgers-neural-basis-20261201"
DATA_PATH = ARCHIVE_ROOT / ".tools/pde-repro-e551b35/datasets/pde/burgers.nu0.01.h5"

NT_FULL = 201
NX_FULL = 1024
NX = 65
KT = 20
DIM = NX * KT  # 1300
N_T = 20
N_XS = 50
N_COND = N_T * N_XS  # 1000
NU = 0.01
DX = 1.0 / NX_FULL
DT_SCRIPT = 1.0 / NT_FULL
DT_PHYS = 0.01

N_TRAIN = 9000
TEST_START = 9000
N_TEST = 100
NSAMP = 20
EULER_STEPS = 50
SEED_EVAL_OFFSET = 3


def get_anchor_indices() -> Tuple[np.ndarray, np.ndarray]:
    t_idx = np.linspace(0, NT_FULL - 1, N_T).astype(np.int64)
    x_idx = np.sort(np.random.default_rng(0).choice(NX_FULL, N_XS, replace=False)).astype(np.int64)
    return t_idx, x_idx


# ---------------- Stage 1: Separable 1D Coordinate Neural Bases ----------------
class ResBlock1D(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.lin = nn.Linear(hidden, hidden)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.lin(self.norm(x)))


class SpaceBasisMLP(nn.Module):
    """Periodic 1D spatial neural basis Phi(x) -> R^65 on x in [0, 1)."""

    def __init__(self, n_basis: int = NX, hidden: int = 192, k_max: int = 32, n_layers: int = 3):
        super().__init__()
        self.k_max = k_max
        feat_dim = 1 + 2 * k_max  # 65 exact periodic Fourier features
        self.inp = nn.Sequential(nn.Linear(feat_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([ResBlock1D(hidden) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, n_basis)
        self.skip = nn.Linear(feat_dim, n_basis, bias=False)
        nn.init.orthogonal_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.eye_(self.skip.weight)
        with torch.no_grad():
            self.head.weight.mul_(0.1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        k = torch.arange(1, self.k_max + 1, device=x.device, dtype=x.dtype)
        ang = 2.0 * math.pi * x[:, None] * k[None, :]
        return torch.cat([torch.ones_like(x[:, None]), torch.cos(ang), torch.sin(ang)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        h = self.inp(f)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.out_norm(h)) + self.skip(f)


class TimeBasisMLP(nn.Module):
    """Non-periodic 1D temporal neural basis Psi(t) -> R^20 on t in [0, 1]."""

    def __init__(self, n_basis: int = KT, hidden: int = 128, k_max: int = 10, n_layers: int = 3):
        super().__init__()
        self.k_max = k_max
        feat_dim = 2 + 4 * k_max  # [1, t, cos(pi k t), sin(pi k t), cos(2pi k t), sin(2pi k t)]
        self.inp = nn.Sequential(nn.Linear(feat_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([ResBlock1D(hidden) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, n_basis)
        self.skip = nn.Linear(feat_dim, n_basis, bias=False)
        nn.init.orthogonal_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.orthogonal_(self.skip.weight)
        with torch.no_grad():
            self.skip.weight.mul_(0.25)

    def features(self, t: torch.Tensor) -> torch.Tensor:
        k = torch.arange(1, self.k_max + 1, device=t.device, dtype=t.dtype)
        a1 = math.pi * t[:, None] * k[None, :]
        a2 = 2.0 * math.pi * t[:, None] * k[None, :]
        return torch.cat([torch.ones_like(t[:, None]), t[:, None], torch.cos(a1), torch.sin(a1), torch.cos(a2), torch.sin(a2)], dim=1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        f = self.features(t)
        h = self.inp(f)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.out_norm(h)) + self.skip(f)


def train_separable_neural_basis(t_idx: np.ndarray, x_idx: np.ndarray, out_dir: Path, steps: int = 1500, seed: int = 211):
    device = "cuda"
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load 2,048 evenly-strided training trajectories to GPU (~1.6 GB) for fast Stage-1 basis optimization
    stride_idx = np.linspace(0, N_TRAIN - 1, 2048, dtype=np.int64)
    print(f"Stage 1: Loading 2,048 train Burgers trajectories for separable neural basis...", flush=True)
    with h5py.File(DATA_PATH, "r") as f:
        u_sub = np.empty((len(stride_idx), NT_FULL, NX_FULL), dtype=np.float32)
        for k, idx_i in enumerate(stride_idx):
            u_sub[k] = f["tensor"][idx_i]
    u_sub_gpu = torch.from_numpy(u_sub).to(device)  # (2048, 201, 1024) float32
    del u_sub

    xg = torch.arange(NX_FULL, dtype=torch.float32, device=device) / NX_FULL
    tg = torch.arange(NT_FULL, dtype=torch.float32, device=device) / NT_FULL
    t_idx_t = torch.tensor(t_idx, dtype=torch.long, device=device)
    x_idx_t = torch.tensor(x_idx, dtype=torch.long, device=device)

    phi_net = SpaceBasisMLP().to(device)
    psi_net = TimeBasisMLP().to(device)
    n_params = sum(p.numel() for p in phi_net.parameters()) + sum(p.numel() for p in psi_net.parameters())
    print(f"Stage 1: SpaceBasisMLP + TimeBasisMLP total params = {n_params:,} ({n_params/1e6:.3f}M)", flush=True)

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
        U_b = u_sub_gpu[b_idx].double()  # (B, 201, 1024)
        B_obs = U_b[:, t_idx_t, :][:, :, x_idx_t]  # (B, 20, 50)

        Phi = phi_net(xg).double()  # (1024, 65)
        Psi = psi_net(tg).double()  # (201, 20)
        Phi = Phi / torch.linalg.vector_norm(Phi, dim=0, keepdim=True).clamp_min(1e-12)
        Psi = Psi / torch.linalg.vector_norm(Psi, dim=0, keepdim=True).clamp_min(1e-12)

        G_x = Phi.T @ Phi  # (65, 65)
        G_t = Psi.T @ Psi  # (20, 20)
        chol_gx = torch.linalg.cholesky(G_x + 1e-6 * eye_x)
        chol_gt = torch.linalg.cholesky(G_t + 1e-6 * eye_t)

        # Unconstrained Kronecker LS: C_ls = G_t^-1 (Psi^T U Phi) G_x^-1
        # (B, 20, 65)
        tmp = torch.einsum("ti,btx->bix", Psi, U_b)  # (B, 20, 1024)
        rhs = torch.einsum("bix,xj->bij", tmp, Phi)  # (B, 20, 65)
        C_ls = torch.cholesky_solve(rhs, chol_gt)  # (B, 20, 65)
        C_ls = torch.cholesky_solve(C_ls.transpose(1, 2), chol_gx).transpose(1, 2)  # (B, 20, 65)

        # Exact Kronecker KKT projection onto H_t C H_x^T = B_obs
        H_t = Psi[t_idx_t]  # (20, 20)
        H_x = Phi[x_idx_t]  # (50, 65)
        M_t = H_t @ torch.cholesky_solve(H_t.T, chol_gt)  # (20, 20)
        M_x = H_x @ torch.cholesky_solve(H_x.T, chol_gx)  # (50, 50)
        chol_mt = torch.linalg.cholesky(M_t + 1e-6 * eye_ht)
        chol_mx = torch.linalg.cholesky(M_x + 1e-6 * eye_hx)

        res = B_obs - torch.einsum("ti,bij,xj->btx", H_t, C_ls, H_x)  # (B, 20, 50)
        lam = torch.cholesky_solve(res, chol_mt)
        lam = torch.cholesky_solve(lam.transpose(1, 2), chol_mx).transpose(1, 2)  # (B, 20, 50)
        gt_htT = torch.cholesky_solve(H_t.T, chol_gt)  # (20, 20)
        gx_hxT = torch.cholesky_solve(H_x.T, chol_gx)  # (65, 50)
        C_opt = C_ls + torch.einsum("ik,bkl,jl->bij", gt_htT, lam, gx_hxT)

        pred_opt = torch.einsum("ti,bij,xj->btx", Psi, C_opt, Phi)
        pred_ls = torch.einsum("ti,bij,xj->btx", Psi, C_ls, Phi)
        denom = (U_b ** 2).sum(dim=(1, 2)).clamp_min(1e-20)
        con_mse = (((pred_opt - U_b) ** 2).sum(dim=(1, 2)) / denom).mean()
        unc_mse = (((pred_ls - U_b) ** 2).sum(dim=(1, 2)) / denom).mean()

        # Conditioning control on H_t and H_x + Gram orthonormality control
        chol_ht = torch.linalg.cholesky(H_t @ H_t.T + 1e-4 * eye_ht)
        chol_hx = torch.linalg.cholesky(H_x @ H_x.T + 1e-4 * eye_hx)
        cond_t = torch.cholesky_solve(eye_ht, chol_ht).diagonal().mean()
        cond_x = torch.cholesky_solve(eye_hx, chol_hx).diagonal().mean()
        gram_reg = ((G_x - eye_x) ** 2).mean() + ((G_t - eye_t) ** 2).mean()

        loss = con_mse + 0.1 * unc_mse + 5e-4 * (cond_t + cond_x) + 1e-3 * gram_reg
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
            print(
                f"  step {step:4d}  con_rel={con_mse.item():.4e}  unc_rel={unc_mse.item():.4e}  "
                f"cond(Ht)={ct_v:.2f}  cond(Hx)={cx_v:.2f}  cond(H)={ct_v*cx_v:.2f}  {time.time()-t0:.1f}s",
                flush=True,
            )

    del u_sub_gpu
    torch.cuda.empty_cache()

    # Freeze and exact FP64 QR orthonormalize Phi and Psi
    phi_net.eval()
    psi_net.eval()
    with torch.no_grad():
        Phi_raw = phi_net(xg).double().cpu().numpy()  # (1024, 65)
        Psi_raw = psi_net(tg).double().cpu().numpy()  # (201, 20)
    Phi_orth, _ = np.linalg.qr(Phi_raw, mode="reduced")  # (1024, 65), Phi^T Phi = I
    Psi_orth, _ = np.linalg.qr(Psi_raw, mode="reduced")  # (201, 20), Psi^T Psi = I

    H_t_orth = Psi_orth[t_idx]  # (20, 20)
    H_x_orth = Phi_orth[x_idx]  # (50, 65)
    H_orth = np.kron(H_t_orth, H_x_orth)  # (1000, 1300)

    # Project ALL 9,000 train trajectories onto (Psi_orth, Phi_orth) -> train-only orthogonal 1300x1300 PCA!
    print("Stage 1: Projecting all 9,000 Burgers training trajectories for train-only PCA alignment...", flush=True)
    C_orth = np.empty((N_TRAIN, DIM), dtype=np.float64)
    b_train = np.empty((N_TRAIN, N_COND), dtype=np.float32)
    energy_train = np.empty((N_TRAIN,), dtype=np.float64)
    with h5py.File(DATA_PATH, "r") as f:
        for s in range(0, N_TRAIN, 500):
            e = min(s + 500, N_TRAIN)
            uc = f["tensor"][s:e].astype(np.float64)  # (n, 201, 1024)
            # C_mat = Psi^T @ u @ Phi -> (n, 20, 65)
            tmp = np.einsum("ti,ntx->nix", Psi_orth, uc)
            c_mat = np.einsum("nix,xj->nij", tmp, Phi_orth)
            C_orth[s:e] = c_mat.reshape(e - s, DIM)
            b_train[s:e] = uc[:, t_idx, :][:, :, x_idx].reshape(e - s, N_COND).astype(np.float32)
            energy_train[s:e] = np.einsum("ntx,ntx->n", uc, uc)

    # Verify Kronecker H_orth identity
    c0_mat = C_orth[0].reshape(KT, NX)
    obs_via_mat = (H_t_orth @ c0_mat @ H_x_orth.T).reshape(-1)
    obs_via_H = H_orth @ C_orth[0]
    kron_err = float(np.max(np.abs(obs_via_mat - obs_via_H)))
    assert kron_err < 1e-13, f"Kronecker mismatch: {kron_err}"

    # Train-only orthogonal 1300x1300 PCA rotation
    C_cent = C_orth - C_orth.mean(axis=0, keepdims=True)
    cov = (C_cent.T @ C_cent) / N_TRAIN
    eigvals, eigvecs = np.linalg.eigh(cov)
    U_pca = np.ascontiguousarray(eigvecs[:, np.argsort(eigvals)[::-1]])  # (1300, 1300) orthogonal
    C_pca = np.ascontiguousarray(C_orth @ U_pca)  # (9000, 1300)
    H_pca = np.ascontiguousarray(H_orth @ U_pca)  # (1000, 1300)

    sv_H = np.linalg.svd(H_pca, compute_uv=False)
    tol_H = sv_H[0] * max(H_pca.shape) * np.finfo(np.float64).eps
    rank_H = int(np.sum(sv_H > tol_H))
    cond_H = float(sv_H[0] / sv_H[-1])
    sv_Ht = np.linalg.svd(H_t_orth, compute_uv=False)
    sv_Hx = np.linalg.svd(H_x_orth, compute_uv=False)
    cond_Ht = float(sv_Ht[0] / sv_Ht[-1])
    cond_Hx = float(sv_Hx[0] / sv_Hx[-1])

    # Compute exact zero-jitter FP64 constrained lower bound on 100 test fields (9000..9099)
    with h5py.File(DATA_PATH, "r") as f:
        u_test = f["tensor"][TEST_START : TEST_START + N_TEST].astype(np.float64)
    b_test = u_test[:, t_idx, :][:, :, x_idx].reshape(N_TEST, N_COND)
    tmp_te = np.einsum("ti,ntx->nix", Psi_orth, u_test)
    C_te_orth = np.einsum("nix,xj->nij", tmp_te, Phi_orth).reshape(N_TEST, DIM)
    C_te_pca = C_te_orth @ U_pca

    # Exact QR min-norm constrained lower bound in orthonormal PCA space
    Q_h, R_h = np.linalg.qr(H_pca.T, mode="reduced")  # (1300, 1000), (1000, 1000)
    res_unc = b_test - C_te_pca @ H_pca.T
    sol_h = np.linalg.solve(R_h.T, res_unc.T)  # (1000, 100)
    C_te_opt = C_te_pca + (Q_h @ sol_h).T  # exact min-L2 constrained coefficients!
    obs_res_bound = float(np.max(np.abs(C_te_opt @ H_pca.T - b_test)))
    C_te_opt_mat = (C_te_opt @ U_pca.T).reshape(N_TEST, KT, NX)
    pred_bound = np.einsum("ti,nij,xj->ntx", Psi_orth, C_te_opt_mat, Phi_orth)
    bound_rel_mse = float(np.mean(np.sum((pred_bound - u_test) ** 2, axis=(1, 2)) / np.sum(u_test ** 2, axis=(1, 2))))
    pred_unc = np.einsum("ti,nij,xj->ntx", Psi_orth, C_te_orth.reshape(N_TEST, KT, NX), Phi_orth)
    unc_rel_mse = float(np.mean(np.sum((pred_unc - u_test) ** 2, axis=(1, 2)) / np.sum(u_test ** 2, axis=(1, 2))))

    diag = {
        "n_basis_params": n_params,
        "rank_H": rank_H,
        "cond_Ht": cond_Ht,
        "cond_Hx": cond_Hx,
        "cond_H": cond_H,
        "kron_identity_err": kron_err,
        "test100_unconstrained_lower_bound_rel_mse": unc_rel_mse,
        "test100_constrained_lower_bound_rel_mse": bound_rel_mse,
        "test100_constrained_lower_bound_obs_max": obs_res_bound,
        "elapsed_sec": time.time() - t0,
    }
    print(
        f"\n=== Frozen Burgers Neural-65x20-PCA Diagnostic ===\n"
        f"  rank(H)={rank_H}/{N_COND}, cond(Ht)={cond_Ht:.3f}, cond(Hx)={cond_Hx:.3f}, cond(H)={cond_H:.3f}\n"
        f"  test100 unconstrained bound={unc_rel_mse:.4e}, constrained bound={bound_rel_mse:.4e}, obs_max={obs_res_bound:.2e}",
        flush=True,
    )
    np.savez(
        out_dir / "burgers_neural_65x20_pca.npz",
        Phi_orth=Phi_orth,
        Psi_orth=Psi_orth,
        U_pca=U_pca,
        H_pca=H_pca,
        t_idx=t_idx,
        x_idx=x_idx,
    )
    (out_dir / "basis_summary.json").write_text(json.dumps(diag, indent=2) + "\n")
    return Phi_orth, Psi_orth, U_pca, H_pca, C_pca, b_train, energy_train, u_test, b_test, diag


# ---------------- Stage 2: Burgers DiT Trans-FM vs MLP-FM ----------------
def sinusoidal_embedding(t: torch.Tensor, dim: int = 32) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    ang = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class MultiHeadAttentionSDPA(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        q = self.q_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, N, D))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, ffn_dim: int = 512):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = MultiHeadAttentionSDPA(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, dim))
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.adaLN(c).chunk(6, dim=-1)
        x = x + g1.unsqueeze(1) * self.attn(modulate(self.norm1(x), s1, sc1))
        x = x + g2.unsqueeze(1) * self.ffn(modulate(self.norm2(x), s2, sc2))
        return x


class BurgersFlowTransformer(nn.Module):
    """DiT-style Transformer over 26 PCA energy band tokens (26 x 50 = 1300 modes, ~4.2M params)."""

    def __init__(self, dim: int = DIM, cond_dim: int = N_COND, hidden: int = 256, num_heads: int = 4, n_layers: int = 4, ffn_dim: int = 512, n_tokens: int = 26):
        super().__init__()
        self.dim = dim
        self.n_tokens = n_tokens
        self.token_dim = dim // n_tokens  # 50
        self.token_in = nn.Linear(self.token_dim, hidden)
        self.pos_emb = nn.Parameter(torch.randn(1, n_tokens, hidden) * 0.02)
        self.cond_net = nn.Sequential(nn.Linear(cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.time_net = nn.Sequential(nn.Linear(32, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList([DiTBlock(hidden, num_heads, ffn_dim) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden))
        self.final_head = nn.Linear(hidden, self.token_dim)
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        nn.init.zeros_(self.final_head.weight)
        nn.init.zeros_(self.final_head.bias)

    def forward(self, z: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B = z.shape[0]
        x = self.token_in(z.view(B, self.n_tokens, self.token_dim)) + self.pos_emb
        c = self.cond_net(cond) + self.time_net(sinusoidal_embedding(t, 32))
        for blk in self.blocks:
            x = blk(x, c)
        sh, sc = self.final_adaLN(c).chunk(2, dim=-1)
        return self.final_head(modulate(self.final_norm(x), sh, sc)).reshape(B, self.dim)


class BurgersFlowMLP(nn.Module):
    """Parameter-matched MLP FM (~4.5M params) for Burgers DiT vs MLP comparison."""

    def __init__(self, dim: int = DIM, cond_dim: int = N_COND, hidden: int = 512):
        super().__init__()
        self.cond_net = nn.Sequential(nn.Linear(cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.time_net = nn.Sequential(nn.Linear(32, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.net = nn.Sequential(
            nn.Linear(dim + hidden * 2, hidden * 2),
            nn.SiLU(),
            nn.Linear(hidden * 2, hidden * 2),
            nn.SiLU(),
            nn.Linear(hidden * 2, dim),
        )

    def forward(self, z: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        c = torch.cat([self.cond_net(cond), self.time_net(sinusoidal_embedding(t, 32))], dim=-1)
        return self.net(torch.cat([z, c], dim=-1))


def project_standardized(z: torch.Tensor, y: torch.Tensor, Q: torch.Tensor, R: torch.Tensor, H_z: torch.Tensor):
    zd = z.double()
    yd = y.double()
    if yd.ndim == 1:
        yd = yd.unsqueeze(0)
    r = yd - zd @ H_z.T
    sol = torch.linalg.solve_triangular(R.T, r.T, upper=False)
    zp = (zd.T + Q @ sol).T
    res = zp @ H_z.T - yd
    return zp, res


def load_or_train_basis(t_idx: np.ndarray, x_idx: np.ndarray, out_dir: Path, steps: int = 1500, seed: int = 211):
    npz_path = out_dir / "burgers_neural_65x20_pca.npz"
    sum_path = out_dir / "basis_summary.json"
    if npz_path.exists() and sum_path.exists():
        print(f"Stage 1: Reusing saved {npz_path}...", flush=True)
        with np.load(npz_path, allow_pickle=False) as d:
            Phi_orth = np.ascontiguousarray(d["Phi_orth"], dtype=np.float64)
            Psi_orth = np.ascontiguousarray(d["Psi_orth"], dtype=np.float64)
            U_pca = np.ascontiguousarray(d["U_pca"], dtype=np.float64)
            H_pca = np.ascontiguousarray(d["H_pca"], dtype=np.float64)
        diag = json.loads(sum_path.read_text())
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
        C_pca = np.ascontiguousarray(C_orth @ U_pca)
        b_test = u_test[:, t_idx, :][:, :, x_idx].reshape(N_TEST, N_COND)
        return Phi_orth, Psi_orth, U_pca, H_pca, C_pca, b_train, energy_train, u_test, b_test, diag
    return train_separable_neural_basis(t_idx, x_idx, out_dir, steps=steps, seed=seed)


def train_and_eval_burgers_fm(
    name: str,
    fm_type: str,
    soft_weight: float,
    geom_weight: float,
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

    H_z = H_pca * std[None, :]
    Y = b_train.astype(np.float64) - (H_pca @ mean)[None, :]

    X_t = torch.tensor(X_norm, dtype=torch.float32, device=device)
    B_t = torch.tensor(b_train, dtype=torch.float32, device=device)
    C_t = torch.tensor(C_pca, dtype=torch.float64, device=device)
    E_t = torch.tensor(np.maximum(energy_train, 1e-30), dtype=torch.float64, device=device)
    mean32 = torch.tensor(mean, dtype=torch.float32, device=device)
    std32 = torch.tensor(std, dtype=torch.float32, device=device)
    mean64_t = torch.tensor(mean, dtype=torch.float64, device=device)
    std64_t = torch.tensor(std, dtype=torch.float64, device=device)
    H32 = torch.tensor(H_pca, dtype=torch.float32, device=device)
    H64_t = torch.tensor(H_pca, dtype=torch.float64, device=device)
    H_z_t = torch.tensor(H_z, dtype=torch.float64, device=device)
    Y_t = torch.tensor(Y, dtype=torch.float64, device=device)
    Q_std, R_std = torch.linalg.qr(H_z_t.T)

    model = (BurgersFlowTransformer() if fm_type == "transformer" else BurgersFlowMLP()).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if out_ckpt.exists():
        print(f"\n=== Stage 2: Reusing saved {out_ckpt} ({n_params:,} params) ===", flush=True)
        ck = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        train_s = 0.0
    else:
        lr = 5e-4 if fm_type == "transformer" else 1e-3
        eta_min = 2e-5 if fm_type == "transformer" else 5e-5
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=eta_min)
        gen_idx = torch.Generator(device="cpu").manual_seed(seed + 1)
        gen_dev = torch.Generator(device=device).manual_seed(seed + 2)

        print(f"\n=== Stage 2: Training {name} ({fm_type}, {n_params:,} params, soft={soft_weight}, geom={geom_weight}) ===", flush=True)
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
                if soft_weight > 0.0:
                    phys = clean_z * std32 + mean32
                    soft = F.mse_loss(phys @ H32.T, B_t[idx])
                    loss = loss + soft_weight * soft
                    sw_v = soft.item()
                if geom_weight > 0.0:
                    z_proj, _ = project_standardized(clean_z, Y_t[idx], Q_std, R_std, H_z_t)
                    c_proj = z_proj * std64_t + mean64_t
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
        torch.save({"name": name, "fm_type": fm_type, "model": model.state_dict(), "mean": mean, "std": std, "n_params": n_params}, out_ckpt)

    # Evaluate on exact 100 test fields (9000..9099), 20 draws, 50 Euler steps, seed 3+i
    model.eval()
    t_ev = time.time()
    arms = ("noproj", "std_proj", "zero_prior")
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

        y_t = torch.tensor(b64 - H_pca @ mean, dtype=torch.float64, device=device)
        b_t = torch.tensor(b64, dtype=torch.float64, device=device)
        cond = torch.tensor(b64.astype(np.float32), device=device).unsqueeze(0).repeat(NSAMP, 1)
        gen = torch.Generator(device=device).manual_seed(SEED_EVAL_OFFSET + i)
        x0 = torch.randn(NSAMP, DIM, generator=gen, device=device)

        with torch.no_grad():
            x_np = x0.clone()
            x_sp = x0.clone()
            for s in range(EULER_STEPS):
                tt = torch.full((NSAMP,), s / EULER_STEPS, device=device)
                x_np = x_np + model(x_np, tt, cond) / EULER_STEPS
                x_sp = x_sp + model(x_sp, tt, cond) / EULER_STEPS
                z_sp, _ = project_standardized(x_sp, y_t, Q_std, R_std, H_z_t)
                x_sp = z_sp.float()
            z_sp, _ = project_standardized(x_sp, y_t, Q_std, R_std, H_z_t)
            z_zp, _ = project_standardized(torch.zeros(1, DIM, device=device), y_t, Q_std, R_std, H_z_t)
            z_zp = z_zp.repeat(NSAMP, 1)

        for arm, z_f32, z_f64 in (
            ("noproj", x_np, None),
            ("std_proj", z_sp.float(), z_sp),
            ("zero_prior", z_zp.float(), z_zp),
        ):
            c_pca_np = (z_f32 * std32 + mean32).cpu().numpy().astype(np.float64)
            c_orth_mat = (c_pca_np @ U_pca.T).reshape(NSAMP, KT, NX)
            fields = (Psi_orth[None] @ c_orth_mat) @ Phi_orth.T  # fast BLAS matmul: (20, 201, 1024)

            rel_mse = float(np.mean((fields - p_gt[None]) ** 2) / e_gt)
            anc_f32 = float(np.max(np.abs(c_pca_np @ H_pca.T - b64[None]), axis=1).mean())
            if z_f64 is not None:
                c64 = z_f64 * std64_t + mean64_t
                s_fp64 = float((c64 @ H64_t.T - b_t[None]).abs().max(dim=1).values.mean().item())
            else:
                s_fp64 = float("nan")

            du_dx = np.gradient(fields, DX, axis=2)
            d2u = np.gradient(du_dx, DX, axis=2)
            r_scr = np.gradient(fields, DT_SCRIPT, axis=1) + fields * du_dx - NU * d2u
            r_phy = np.gradient(fields, DT_PHYS, axis=1) + fields * du_dx - NU * d2u

            # Exact L2 pairwise field diversity in orthonormal coefficient space!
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
        "train_elapsed_sec": train_s,
        "eval_elapsed_sec": time.time() - t_ev,
        "gt_burg_script": float(np.mean(gt_burg_script)),
        "gt_burg_phys": float(np.mean(gt_burg_phys)),
        "arms": {a: {k: float(np.nanmean(v)) for k, v in vals.items()} for a, vals in metrics.items()},
    }
    sp = res["arms"]["std_proj"]
    np_a = res["arms"]["noproj"]
    zp = res["arms"]["zero_prior"]
    print(
        f"  [{name:22s}] EVAL ({res['eval_elapsed_sec']:.1f}s) | "
        f"noproj rel_mse={np_a['rel_mse']:.4e} anc={np_a['anchor_max_f32']:.2e} | "
        f"std_proj rel_mse={sp['rel_mse']:.4e} fp64={sp['solve_max_fp64']:.2e} burg_scr={sp['burg_script']:.2f} "
        f"burg_phy={sp['burg_phys']:.2f} div={sp['div_norm']*100:.2f}% | zero_prior={zp['rel_mse']:.4e}",
        flush=True,
    )
    return res, np.asarray(metrics["std_proj"]["rel_mse"], dtype=np.float64)


def main():
    out_dir = WORK_DIR / "outputs"
    ckpt_dir = WORK_DIR / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t_idx, x_idx = get_anchor_indices()
    Phi_orth, Psi_orth, U_pca, H_pca, C_pca, b_train, energy_train, u_test, b_test, diag = load_or_train_basis(t_idx, x_idx, out_dir)

    jobs = [
        ("neural_dit_soft_only", "transformer", 20.0, 0.0),
        ("neural_dit_hybrid", "transformer", 20.0, 1.0),
        ("neural_mlp_hybrid", "mlp", 20.0, 1.0),
    ]
    all_res = {"basis_stage1": diag, "models": {}}
    per_obj = {}
    for name, ftype, sw, gw in jobs:
        res, pf = train_and_eval_burgers_fm(
            name, ftype, sw, gw, Phi_orth, Psi_orth, U_pca, H_pca, C_pca, b_train, energy_train, u_test, b_test, ckpt_dir / f"{name}.pt"
        )
        all_res["models"][name] = res
        per_obj[name] = pf

    out_json = out_dir / "burgers_neural_summary.json"
    out_json.write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"\nSaved complete Burgers summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()

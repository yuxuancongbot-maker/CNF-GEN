#!/usr/bin/env python3
"""3D Shape Completion 2x2 Ablation: MLP-512 vs Transformer-512 Basis x MLP-FM vs DiT Transformer-FM.

Evaluates on the exact same 1,024 train / 64 held-out test ShapeNet chairs (64^3 TSDF,
32 visible surface anchors) used in shape3d-neural-basis-probe-20261128.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

WORK_DIR = Path("/home/gcp-vm-new/workspace/cvpr2027/.tools/shape3d-transformer-ablation-20261201")
SOURCE = Path("/home/gcp-vm-new/workspace/cvpr2027/.tools/sdfusion-pretrain/overnight-20261118/data")
V2 = Path("/home/gcp-vm-new/workspace/cvpr2027/.tools/hunyuan3d-cnf-v2-20261125")
if str(V2 / "scripts") not in sys.path:
    sys.path.insert(0, str(V2 / "scripts"))

from hy3d_cnf_core import (  # noqa: E402
    N_SURFACE,
    camera_from_npz,
    chamfer_symmetric,
    classify_visible,
    extract_surface,
    grid_points,
    load_json,
    sample_surface,
)

K_BASIS = 512
RES = 64
N_ANC = 32
COND_DIM = N_ANC * 6  # 32 * (xyz + normal) = 192
SHOWCASE = ["8c2a3ae39c", "1d9dbebcbb", "884341d10a"]


class NeuralBasis3D(nn.Module):
    """Darcy-style 4-layer residual coordinate MLP outputting K=512 continuous 3D basis functions."""

    def __init__(self, k_basis: int = K_BASIS, hidden: int = 256, n_freqs: int = 6):
        super().__init__()
        self.freqs = (2.0 ** torch.arange(n_freqs, dtype=torch.float32)) * math.pi
        in_dim = 3 + 6 * n_freqs
        self.inp = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            for _ in range(3)
        ])
        self.norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, k_basis)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        freqs = self.freqs.to(device=x.device, dtype=x.dtype)
        ang = x[..., None] * freqs[None, None, :]
        enc = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).reshape(x.shape[0], -1)
        return torch.cat([x, enc], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.inp(self.encode(x)))
        for blk in self.blocks:
            h = h + 0.5 * blk(h)
        return self.out(self.norm(h))


def trilinear_eval_grid(vol_k: np.ndarray, pts: np.ndarray) -> np.ndarray:
    coords = (pts + 1.0) * 0.5 * (RES - 1)
    out = np.empty((len(pts), vol_k.shape[-1]), dtype=np.float64)
    for k in range(vol_k.shape[-1]):
        out[:, k] = map_coordinates(vol_k[..., k], coords.T, order=1, mode="nearest")
    return out


# ---------------- Transformer 3D Basis (~0.56M params, matched to 0.54M MLP-512) ----------------
class MultiHeadAttentionSDPA(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        B, Nq, D = q_in.shape
        Nk = kv_in.shape[1]
        q = self.q_proj(q_in).view(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, Nq, D))


class SelfAttnBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, ffn_dim: int = 256):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttentionSDPA(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class CrossAttnBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, ffn_dim: int = 256):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = MultiHeadAttentionSDPA(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, dim))

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q = q + self.attn(self.norm_q(q), self.norm_kv(kv))
        q = q + self.ffn(self.norm2(q))
        return q


class TransformerBasis3D(nn.Module):
    """Cross-Attention / Perceiver 3D neural basis Phi_theta(x,y,z) -> R^{512} (~0.56M params)."""

    def __init__(
        self,
        k_basis: int = K_BASIS,
        dim: int = 128,
        num_heads: int = 4,
        ffn_dim: int = 256,
        n_latents: int = 64,
        n_freqs: int = 6,
    ):
        super().__init__()
        self.freqs = (2.0 ** torch.arange(n_freqs, dtype=torch.float32)) * math.pi
        in_dim = 3 + 6 * n_freqs
        self.q_in = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.latents = nn.Parameter(torch.randn(1, n_latents, dim) * 0.02)
        self.self_blk = SelfAttnBlock(dim, num_heads, ffn_dim)
        self.cross_blks = nn.ModuleList([CrossAttnBlock(dim, num_heads, ffn_dim) for _ in range(2)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, k_basis)
        self.skip = nn.Linear(in_dim, k_basis, bias=False)
        nn.init.orthogonal_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.orthogonal_(self.skip.weight)
        with torch.no_grad():
            self.skip.weight.mul_(0.25)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        freqs = self.freqs.to(device=x.device, dtype=x.dtype)
        ang = x[..., None] * freqs[None, None, :]
        enc = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).reshape(x.shape[0], -1)
        return torch.cat([x, enc], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encode(x)
        q = self.q_in(feats).unsqueeze(0)
        ctx = self.self_blk(self.latents)
        for blk in self.cross_blks:
            q = blk(q, ctx)
        return self.out(self.norm(q.squeeze(0))) + self.skip(feats)


# ---------------- Stage 2 Flow Matching Models (MLP vs DiT Transformer) ----------------
def sinusoidal_embedding(t: torch.Tensor, dim: int = 32) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    ang = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class Shape3DFlowMLP(nn.Module):
    """Matched conditional Flow Matching MLP (~3.5M params)."""

    def __init__(self, dim: int = K_BASIS, cond_dim: int = COND_DIM, hidden: int = 512):
        super().__init__()
        self.cond_net = nn.Sequential(
            nn.Linear(cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU()
        )
        self.time_net = nn.Sequential(
            nn.Linear(32, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU()
        )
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


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, ffn_dim: int = 384):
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
        x = x + g1.unsqueeze(1) * self.attn(modulate(self.norm1(x), s1, sc1), modulate(self.norm1(x), s1, sc1))
        x = x + g2.unsqueeze(1) * self.ffn(modulate(self.norm2(x), s2, sc2))
        return x


class Shape3DFlowTransformer(nn.Module):
    """DiT-style Transformer Flow Matching over 16 PCA energy band tokens (16 x 32 = 512)."""

    def __init__(
        self,
        dim: int = K_BASIS,
        cond_dim: int = COND_DIM,
        hidden: int = 256,
        num_heads: int = 4,
        n_layers: int = 4,
        ffn_dim: int = 384,
        n_tokens: int = 16,
    ):
        super().__init__()
        self.dim = dim
        self.n_tokens = n_tokens
        self.token_dim = dim // n_tokens  # 32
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
        out = self.final_head(modulate(self.final_norm(x), sh, sc))
        return out.reshape(B, self.dim)


# ---------------- Differentiable Batched FP64 Hard Projection ----------------
def project_batched_fp64(z: torch.Tensor, A_z: torch.Tensor, y: torch.Tensor, jitter: float = 1e-10):
    """Exact min-norm FP64 projection of z (B, K) onto A_z @ z_proj = y, where A_z is (B, M, K)."""
    zd = z.double()
    r = y - torch.bmm(A_z, zd.unsqueeze(-1)).squeeze(-1)  # (B, M)
    AAt = torch.bmm(A_z, A_z.transpose(1, 2))
    eye_m = torch.eye(A_z.shape[1], dtype=torch.float64, device=z.device).unsqueeze(0)
    lam = torch.linalg.solve(AAt + jitter * eye_m, r.unsqueeze(-1))  # (B, M, 1)
    zp = zd + torch.bmm(A_z.transpose(1, 2), lam).squeeze(-1)
    res = torch.bmm(A_z, zp.unsqueeze(-1)).squeeze(-1) - y
    return zp, res


# ---------------- Stage 1: Train 3D Basis + QR + Train-Only PCA Alignment ----------------
def train_3d_basis(
    name: str,
    model: nn.Module,
    Y_tr_gpu: torch.Tensor,
    mu_tr_gpu: torch.Tensor,
    Y_tr_c: torch.Tensor,
    anc_tr_gpu: torch.Tensor,
    mu_tr_anc: torch.Tensor,
    xyz_gpu: torch.Tensor,
    active_idx: torch.Tensor,
    test_data: list[dict],
    mu_test_val: list[np.ndarray],
    steps: int = 800,
):
    t0 = time.perf_counter()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Stage 1: Training {name} ({n_params:,} params, {steps} steps) ===", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    B = 16
    N_VOL = 4096
    eye_k = torch.eye(K_BASIS, device="cuda")
    eye_m = torch.eye(N_ANC, device="cuda")
    n_train = Y_tr_gpu.shape[0]

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        b_idx = torch.randint(0, n_train, (B,), device="cuda")
        v_act = active_idx[torch.randint(0, len(active_idx), (3072,), device="cuda")]
        v_uni = torch.randint(0, RES**3, (1024,), device="cuda")
        v_idx = torch.cat([v_act, v_uni], dim=0)

        phi_v = model(xyz_gpu[v_idx])
        G_v = (phi_v.T @ phi_v) / N_VOL + 1e-3 * eye_k
        y_b = Y_tr_c[b_idx][:, v_idx]
        c_unc = torch.linalg.solve(G_v, (phi_v.T @ y_b.T) / N_VOL).T

        anc_b = anc_tr_gpu[b_idx].reshape(-1, 3)
        A_b = model(anc_b).reshape(B, N_ANC, K_BASIS)
        target_b = -mu_tr_anc[b_idx]
        AAt = torch.bmm(A_b, A_b.transpose(1, 2)) + 1e-4 * eye_m[None]
        resid_b = target_b - torch.bmm(A_b, c_unc.unsqueeze(-1)).squeeze(-1)
        lam = torch.linalg.solve(AAt, resid_b.unsqueeze(-1))
        c_con = c_unc + torch.bmm(A_b.transpose(1, 2), lam).squeeze(-1)

        pred_b = c_con @ phi_v.T
        w_surf = 1.0 + 4.0 * torch.exp(-((y_b + mu_tr_gpu[:, v_idx]) / 0.05) ** 2)
        loss_rec = torch.mean(w_surf * (pred_b - y_b) ** 2)
        loss_gram = 1e-4 * torch.mean((G_v - eye_k) ** 2)
        loss = loss_rec + loss_gram
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if step in (1, 200, 400, 600, steps):
            print(f"  [{name}] step {step:3d}/{steps} | rec={loss_rec.item():.3e} | gram={loss_gram.item():.2e} | {time.perf_counter()-t0:.1f}s", flush=True)

    # Evaluate on 64^3 grid in FP64 -> QR orthonormalize -> train-only orthogonal PCA alignment!
    model.eval()
    phi_raw = np.empty((RES**3, K_BASIS), dtype=np.float64)
    with torch.no_grad():
        for st in range(0, RES**3, 16384):
            phi_raw[st : st + 16384] = model(xyz_gpu[st : st + 16384]).double().cpu().numpy()
    Q_orth, R_orth = np.linalg.qr(phi_raw, mode="reduced")  # (64^3, K)
    R_inv = np.linalg.inv(R_orth)

    # Train-only PCA alignment on Y_tr_c
    Y_tr_c_np = Y_tr_c.cpu().numpy().astype(np.float64)
    C_orth = Y_tr_c_np @ Q_orth  # (1024, K)
    C_cent = C_orth - C_orth.mean(axis=0, keepdims=True)
    cov = (C_cent.T @ C_cent) / C_orth.shape[0]
    eigvals, eigvecs = np.linalg.eigh(cov)
    U_pca = eigvecs[:, np.argsort(eigvals)[::-1]]  # (K, K) orthogonal!
    Phi_pca = np.ascontiguousarray(Q_orth @ U_pca)  # (64^3, K) orthonormal & PCA-aligned!
    T_map = R_inv @ U_pca  # maps raw model(x) -> PCA-aligned orthonormal basis!

    # Evaluate continuous anchor matrices A_train (1024, 32, K) and A_test (64, 32, K) in FP64
    model.double()
    A_train = np.empty((n_train, N_ANC, K_BASIS), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, n_train, 64):
            pts = anc_tr_gpu[i : i + 64].double().reshape(-1, 3)
            pv = model(pts).cpu().numpy().reshape(-1, N_ANC, K_BASIS)
            A_train[i : i + 64] = pv @ T_map

    A_test = []
    conds = []
    oracle_fulls = []
    oracle_hids = []
    mu_grid = mu_tr_gpu[0].cpu().numpy().astype(np.float64)
    with torch.no_grad():
        for i, td in enumerate(test_data):
            pts = torch.from_numpy(td["anchors"]).cuda().double()
            Ai = model(pts).cpu().numpy() @ T_map
            A_test.append(Ai)
            s = np.linalg.svd(Ai, compute_uv=False)
            conds.append(float(s[0] / max(s[-1], 1e-30)))
            # Oracle constrained lower bound
            y = td["target_sdf"].reshape(-1).astype(np.float64)
            c_unc = Phi_pca.T @ (y - mu_grid)
            b = -mu_test_val[i]
            u, sv, vt = np.linalg.svd(Ai, full_matrices=False)
            inv_s = np.where(sv > sv[0] * 1e-12, 1.0 / sv, 0.0)
            c_con = c_unc + vt.T @ (inv_s * (u.T @ (b - Ai @ c_unc)))
            vol = (mu_grid + Phi_pca @ c_con).reshape(RES, RES, RES)
            m = extract_surface(vol, -1.0, 1.0, RES)
            if m is not None:
                ps = sample_surface(m[0], m[1], N_SURFACE, td["seed"] + 10000)
                oracle_fulls.append(chamfer_symmetric(ps, td["gt_pts"]))
                ph = ps[~classify_visible(ps, td["cam"], td["view_depth"], td["view_hit"])]
                if len(ph) and len(td["gt_hid"]):
                    oracle_hids.append(chamfer_symmetric(ph, td["gt_hid"]))

    C_train = C_orth @ U_pca  # exact coefficients in Phi_pca!
    info = {
        "n_params": n_params,
        "cond_med": float(np.median(conds)),
        "oracle_full_mean": float(np.mean(oracle_fulls)),
        "oracle_hid_mean": float(np.mean(oracle_hids)),
        "elapsed_s": time.perf_counter() - t0,
    }
    print(
        f"  [{name}] DONE ({info['elapsed_s']:.1f}s) | cond_med={info['cond_med']:.2f} | "
        f"oracle_32val Full={info['oracle_full_mean']:.5f} Hid={info['oracle_hid_mean']:.5f}",
        flush=True,
    )
    return Phi_pca, C_train, A_train, A_test, info


# ---------------- Stage 2: Train Flow Matching Generator ----------------
def train_3d_fm(
    name: str,
    fm_type: str,
    C_train: np.ndarray,
    A_train: np.ndarray,
    mu_tr_anc_np: np.ndarray,
    cond_train: np.ndarray,
    steps: int = 10000,
    batch: int = 64,
    seed: int = 211,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda"

    mean = C_train.mean(axis=0)
    std = C_train.std(axis=0).clip(1e-6)
    X_norm = ((C_train - mean) / std).astype(np.float32)

    # Precompute per-chair standardized constraint matrix A_z = A * std and rhs y = -mu_anc - A @ mean
    A_z_all = A_train * std[None, None, :]  # (1024, 32, 512)
    Y_all = -mu_tr_anc_np.astype(np.float64) - np.einsum("nmk,k->nm", A_train, mean)  # (1024, 32)

    X_t = torch.tensor(X_norm, dtype=torch.float32, device=device)
    Cond_t = torch.tensor(cond_train, dtype=torch.float32, device=device)
    C_t = torch.tensor(C_train, dtype=torch.float64, device=device)
    A_z_t = torch.tensor(A_z_all, dtype=torch.float64, device=device)
    Y_t = torch.tensor(Y_all, dtype=torch.float64, device=device)
    mean64 = torch.tensor(mean, dtype=torch.float64, device=device)
    std64 = torch.tensor(std, dtype=torch.float64, device=device)
    E_t = (C_t ** 2).sum(dim=1).clamp_min(1e-12)

    model = (Shape3DFlowMLP() if fm_type == "mlp" else Shape3DFlowTransformer()).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    lr = 1e-3 if fm_type == "mlp" else 5e-4
    eta_min = 5e-5 if fm_type == "mlp" else 2e-5
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=eta_min)

    print(f"\n=== Stage 2: Training {name} (fm={fm_type}, {n_params:,} params, {steps} steps) ===", flush=True)
    t0 = time.perf_counter()
    n_train = C_train.shape[0]
    model.train()
    for step in range(steps):
        idx = torch.randint(0, n_train, (batch,), device=device)
        target = X_t[idx]
        noise = torch.randn_like(target)
        t = torch.rand(batch, device=device)
        interp = (1.0 - t[:, None]) * noise + t[:, None] * target
        vel = target - noise
        pred = model(interp, t, Cond_t[idx])
        flow = F.mse_loss(pred, vel)
        clean_z = interp + (1.0 - t[:, None]) * pred

        # Soft constraint + exact FP64 hard projection geometry loss
        A_z_b = A_z_t[idx]
        Y_b = Y_t[idx]
        res_soft = torch.bmm(A_z_b, clean_z.double().unsqueeze(-1)).squeeze(-1) - Y_b
        soft = (res_soft ** 2).mean()
        z_proj, res_hard = project_batched_fp64(clean_z, A_z_b, Y_b)
        c_proj = z_proj * std64 + mean64
        geom = (((c_proj - C_t[idx]) ** 2).sum(dim=1) / E_t[idx]).mean()
        loss = flow + 10.0 * soft + 1.0 * geom

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (0, 2500, 5000, 7500, steps - 1):
            print(
                f"  [{name}] step {step:5d} | flow={flow.item():.4f} | soft={soft.item():.2e} | "
                f"geom={geom.item():.3e} | res={res_hard.detach().abs().max().item():.2e} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    model.eval()
    return model, mean, std, n_params, time.perf_counter() - t0


# ---------------- Stage 3: Evaluate on All 64 Held-Out Test Chairs ----------------
def eval_3d_fm(
    name: str,
    model: nn.Module,
    Phi_pca: np.ndarray,
    mu_grid: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    A_test: list[np.ndarray],
    mu_test_val: list[np.ndarray],
    test_data: list[dict],
    n_draws: int = 4,
    euler_steps: int = 50,
):
    device = "cuda"
    mean64_t = torch.tensor(mean, dtype=torch.float64, device=device)
    std64_t = torch.tensor(std, dtype=torch.float64, device=device)
    arms = ("noproj", "std_proj", "zero_prior")
    stats = {a: {"full": [], "hid": [], "sdf_mse": [], "resid": [], "div": [], "fail": 0} for a in arms}
    showcase_meshes = {}
    t0 = time.perf_counter()

    for i, td in enumerate(test_data):
        Ai = A_test[i]
        A_z = torch.tensor(Ai * std[None, :], dtype=torch.float64, device=device).unsqueeze(0).repeat(n_draws, 1, 1)
        y_rhs = torch.tensor(-mu_test_val[i] - Ai @ mean, dtype=torch.float64, device=device).unsqueeze(0).repeat(n_draws, 1)
        cond_vec = np.concatenate([td["anchors"].reshape(-1), td["normals"].reshape(-1)]).astype(np.float32)
        cond = torch.tensor(cond_vec, device=device).unsqueeze(0).repeat(n_draws, 1)

        gen = torch.Generator(device=device).manual_seed(1000 + i)
        x0 = torch.randn(n_draws, K_BASIS, generator=gen, device=device)

        with torch.no_grad():
            x_np = x0.clone()
            x_sp = x0.clone()
            for s in range(euler_steps):
                t = torch.full((n_draws,), s / euler_steps, device=device)
                x_np = x_np + model(x_np, t, cond) / euler_steps
                x_sp = x_sp + model(x_sp, t, cond) / euler_steps
                z_sp, _ = project_batched_fp64(x_sp, A_z, y_rhs)
                x_sp = z_sp.float()
            z_sp, res_sp = project_batched_fp64(x_sp, A_z, y_rhs)
            z_zp, res_zp = project_batched_fp64(torch.zeros_like(x0[:1]), A_z[:1], y_rhs[:1])

        res_np = torch.bmm(A_z, x_np.double().unsqueeze(-1)).squeeze(-1) - y_rhs
        c_np = (x_np.double() * std64_t + mean64_t).cpu().numpy()
        c_sp = (z_sp * std64_t + mean64_t).cpu().numpy()
        c_zp = (z_zp * std64_t + mean64_t).cpu().numpy()

        gt_flat = td["target_sdf"].reshape(-1).astype(np.float64)
        for arm, c_arr, r_t in (
            ("noproj", c_np, res_np),
            ("std_proj", c_sp, res_sp),
            ("zero_prior", c_zp, res_zp),
        ):
            # Pairwise diversity in coefficient space (= exact L2 SDF RMS because Phi_pca is orthonormal!)
            if c_arr.shape[0] > 1:
                pa, pb = np.triu_indices(c_arr.shape[0], k=1)
                div_sdf = float(np.mean(np.sqrt(np.mean((c_arr[pa] - c_arr[pb]) ** 2, axis=1))))
            else:
                div_sdf = 0.0
            stats[arm]["div"].append(div_sdf)
            stats[arm]["resid"].append(float(r_t.abs().max().item()))

            # Evaluate draw 0 mesh + mean over draws for std_proj
            eval_k = c_arr.shape[0] if arm == "std_proj" else 1
            f_list, h_list, m_list = [], [], []
            for d_idx in range(eval_k):
                vol = (mu_grid + Phi_pca @ c_arr[d_idx]).reshape(RES, RES, RES)
                m_list.append(float(np.mean((vol.reshape(-1) - gt_flat) ** 2)))
                mesh = extract_surface(vol, -1.0, 1.0, RES)
                if mesh is None:
                    stats[arm]["fail"] += 1
                    continue
                pts = sample_surface(mesh[0], mesh[1], N_SURFACE, td["seed"] + 10000 + d_idx)
                fc = chamfer_symmetric(pts, td["gt_pts"])
                ph = pts[~classify_visible(pts, td["cam"], td["view_depth"], td["view_hit"])]
                hc = chamfer_symmetric(ph, td["gt_hid"]) if len(ph) and len(td["gt_hid"]) else float("nan")
                f_list.append(fc)
                if math.isfinite(hc):
                    h_list.append(hc)
                if arm == "std_proj" and d_idx == 0 and td["oid"][:10] in SHOWCASE:
                    showcase_meshes[td["oid"][:10]] = (mesh, fc, hc)
            stats[arm]["sdf_mse"].append(float(np.mean(m_list)))
            if f_list:
                stats[arm]["full"].append(float(np.mean(f_list)))
            if h_list:
                stats[arm]["hid"].append(float(np.mean(h_list)))

    summary = {}
    for arm, d in stats.items():
        summary[arm] = {
            "full_mean": float(np.mean(d["full"])) if d["full"] else None,
            "full_med": float(np.median(d["full"])) if d["full"] else None,
            "hid_mean": float(np.mean(d["hid"])) if d["hid"] else None,
            "hid_med": float(np.median(d["hid"])) if d["hid"] else None,
            "sdf_mse": float(np.mean(d["sdf_mse"])),
            "resid_max": float(np.max(d["resid"])),
            "div_rms": float(np.mean(d["div"])),
            "fail": d["fail"],
        }
    sp = summary["std_proj"]
    np_a = summary["noproj"]
    zp = summary["zero_prior"]
    print(
        f"  [{name}] EVAL ({time.perf_counter()-t0:.1f}s) | std_proj Full={sp['full_mean']:.5f} Hid={sp['hid_mean']:.5f} "
        f"res={sp['resid_max']:.2e} div={sp['div_rms']:.4f} | noproj Full={np_a['full_mean']:.5f} | "
        f"zero_prior Full={zp['full_mean']:.5f}",
        flush=True,
    )
    return summary, np.asarray(stats["std_proj"]["full"], dtype=np.float64), showcase_meshes


def main():
    out_dir = WORK_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(111)
    np.random.seed(111)

    t0 = time.perf_counter()
    train_entries = load_json(SOURCE / "train.json")
    test_entries = load_json(SOURCE / "test.json")
    print(f"Loading {len(train_entries)} train + {len(test_entries)} test chairs...", flush=True)

    xyz64, _ = grid_points(RES, -1.0, 1.0, dtype=np.float32)
    Y_train = np.empty((len(train_entries), RES**3), dtype=np.float32)
    anc_train = np.empty((len(train_entries), N_ANC, 3), dtype=np.float32)
    nrm_train = np.empty((len(train_entries), N_ANC, 3), dtype=np.float32)
    for i, e in enumerate(train_entries):
        with np.load(SOURCE / e["path"], allow_pickle=False) as z:
            Y_train[i] = z["target_sdf"].reshape(-1).astype(np.float32)
            anc_train[i] = z["anchors"].astype(np.float32)
            nrm_train[i] = z["normals"].astype(np.float32)
    cond_train = np.concatenate([anc_train.reshape(len(train_entries), -1), nrm_train.reshape(len(train_entries), -1)], axis=1)

    test_data = []
    for i, e in enumerate(test_entries):
        seed = 111 + i
        with np.load(SOURCE / e["path"], allow_pickle=False) as z:
            tsdf = np.asarray(z["target_sdf"], dtype=np.float32)
            cam = camera_from_npz(z)
            vd = np.asarray(z["view_depth"], dtype=np.float64)
            vh = np.asarray(z["view_hit"], dtype=bool)
            anc = np.asarray(z["anchors"], dtype=np.float64)
            nrm = np.asarray(z["normals"], dtype=np.float64)
        gt_m = extract_surface(tsdf, -1.0, 1.0, RES)
        gt_pts = sample_surface(gt_m[0], gt_m[1], N_SURFACE, seed + 7919)
        gt_hid = gt_pts[~classify_visible(gt_pts, cam, vd, vh)]
        test_data.append({
            "oid": e["object_id"], "seed": seed, "target_sdf": tsdf, "cam": cam,
            "view_depth": vd, "view_hit": vh, "anchors": anc, "normals": nrm,
            "gt_m": gt_m, "gt_pts": gt_pts, "gt_hid": gt_hid,
        })
    print(f"Loaded in {time.perf_counter()-t0:.1f}s", flush=True)

    Y_tr_gpu = torch.from_numpy(Y_train).cuda()
    mu_tr_gpu = Y_tr_gpu.mean(dim=0, keepdim=True)
    Y_tr_c = Y_tr_gpu - mu_tr_gpu
    mu_grid = mu_tr_gpu[0].cpu().numpy().astype(np.float64)
    mu_vol = mu_grid.reshape(RES, RES, RES, 1)
    anc_tr_gpu = torch.from_numpy(anc_train).cuda()
    xyz_gpu = torch.from_numpy(xyz64).cuda()
    mu_tr_anc_np = np.stack([trilinear_eval_grid(mu_vol, anc_train[i].astype(np.float64))[:, 0] for i in range(len(train_entries))])
    mu_tr_anc = torch.from_numpy(mu_tr_anc_np).float().cuda()
    mu_test_val = [trilinear_eval_grid(mu_vol, td["anchors"])[:, 0] for td in test_data]
    active_mask = (Y_tr_gpu.abs() < 0.195).float().mean(dim=0) > 0.005
    active_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)

    # ---- Stage 1: Train MLP-512-PCA and Trans-512-PCA ----
    torch.manual_seed(111)
    mlp_basis = NeuralBasis3D(k_basis=K_BASIS, hidden=256, n_freqs=6).cuda()
    Phi_mlp, C_mlp, Atr_mlp, Ate_mlp, info_mlp = train_3d_basis(
        "MLP-512-PCA", mlp_basis, Y_tr_gpu, mu_tr_gpu, Y_tr_c, anc_tr_gpu, mu_tr_anc, xyz_gpu, active_idx, test_data, mu_test_val
    )

    torch.manual_seed(111)
    trans_basis = TransformerBasis3D(k_basis=K_BASIS, dim=128, num_heads=4, ffn_dim=256, n_latents=64, n_freqs=6).cuda()
    Phi_tr, C_tr, Atr_tr, Ate_tr, info_tr = train_3d_basis(
        "Trans-512-PCA", trans_basis, Y_tr_gpu, mu_tr_gpu, Y_tr_c, anc_tr_gpu, mu_tr_anc, xyz_gpu, active_idx, test_data, mu_test_val
    )

    # ---- Stage 2 & 3: Full 2x2 Flow Matching Ablation ----
    cells = [
        ("mlp_basis__mlp_fm", "mlp", Phi_mlp, C_mlp, Atr_mlp, Ate_mlp, info_mlp),
        ("mlp_basis__trans_fm", "transformer", Phi_mlp, C_mlp, Atr_mlp, Ate_mlp, info_mlp),
        ("trans_basis__mlp_fm", "mlp", Phi_tr, C_tr, Atr_tr, Ate_tr, info_tr),
        ("trans_basis__trans_fm", "transformer", Phi_tr, C_tr, Atr_tr, Ate_tr, info_tr),
    ]
    all_results = {"basis_stage1": {"MLP-512-PCA": info_mlp, "Trans-512-PCA": info_tr}, "cells": {}}
    per_chair = {}
    all_showcase = {}

    for cname, fm_type, Phi, C_tr_b, Atr_b, Ate_b, b_info in cells:
        model, mean, std, fm_params, tr_s = train_3d_fm(cname, fm_type, C_tr_b, Atr_b, mu_tr_anc_np, cond_train)
        ev_sum, pf_full, sc_meshes = eval_3d_fm(cname, model, Phi, mu_grid, mean, std, Ate_b, mu_test_val, test_data)
        all_results["cells"][cname] = {
            "fm_type": fm_type,
            "fm_params": fm_params,
            "train_s": tr_s,
            "basis_info": b_info,
            "arms": ev_sum,
        }
        per_chair[cname] = pf_full
        all_showcase[cname] = sc_meshes

    base_pf = per_chair["mlp_basis__mlp_fm"]
    for cname, pf in per_chair.items():
        if cname != "mlp_basis__mlp_fm":
            wins = int(np.sum(pf < base_pf))
            delta_pct = (float(np.mean(pf)) / float(np.mean(base_pf)) - 1.0) * 100.0
            all_results["cells"][cname]["vs_mlp_mlp"] = {"wins_out_of_64": wins, "delta_pct": delta_pct}

    (out_dir / "shape3d_2x2_summary.json").write_text(json.dumps(all_results, indent=2) + "\n")

    # Save showcase meshes (verts + faces + metrics) for crisp matplotlib 3D rendering
    print("\nSaving 3D showcase meshes...", flush=True)
    td_by_oid = {td["oid"][:10]: td for td in test_data}
    cell_order = ["mlp_basis__mlp_fm", "mlp_basis__trans_fm", "trans_basis__mlp_fm", "trans_basis__trans_fm"]
    save_meshes = {}
    for oid in SHOWCASE:
        td = td_by_oid[oid]
        save_meshes[f"gt_{oid}_v"] = td["gt_m"][0].astype(np.float32)
        save_meshes[f"gt_{oid}_f"] = td["gt_m"][1].astype(np.int32)
        for cname in cell_order:
            if oid in all_showcase[cname]:
                m, fc, hc = all_showcase[cname][oid]
                save_meshes[f"{cname}_{oid}_v"] = m[0].astype(np.float32)
                save_meshes[f"{cname}_{oid}_f"] = m[1].astype(np.int32)
                save_meshes[f"{cname}_{oid}_fc"] = np.float64(fc)
                save_meshes[f"{cname}_{oid}_hc"] = np.float64(hc)
    np.savez(out_dir / "showcase_meshes.npz", **save_meshes)

    print("\n================ 3D SHAPE 2x2 ABLATION SUMMARY ================", flush=True)
    for cname in cell_order:
        c = all_results["cells"][cname]
        sp = c["arms"]["std_proj"]
        np_a = c["arms"]["noproj"]
        zp = c["arms"]["zero_prior"]
        extra = ""
        if "vs_mlp_mlp" in c:
            v = c["vs_mlp_mlp"]
            extra = f" | vs MLP+MLP: {v['delta_pct']:+.2f}% ({v['wins_out_of_64']}/64 wins)"
        print(
            f"{cname:22s} | cond={c['basis_info']['cond_med']:5.2f} | "
            f"noproj={np_a['full_mean']:.5f} | std_proj Full={sp['full_mean']:.5f} Hid={sp['hid_mean']:.5f} "
            f"(res={sp['resid_max']:.2e}, div={sp['div_rms']:.4f}) | zp={zp['full_mean']:.5f}{extra}",
            flush=True,
        )


if __name__ == "__main__":
    main()

"""Parameter-matched Transformer alternatives for Darcy CNF 2x2 ablation.

1. CoordinateBasisTransformer (~0.45M params, matched to 0.41M CoordinateBasisMLP):
   - Sensor-aware Cross-Attention / Perceiver neural basis:
     * 200 sensor coordinate tokens + 32 learnable global tokens (232 context tokens)
     * 1 Self-Attention Transformer block over context tokens
     * 2 Cross-Attention Transformer blocks where continuous query coordinates (x, y)
       attend to the 232 context tokens using PyTorch SDPA (O(N * M), linear in grid size)
     * Linear head + linear skip from 130-dim Fourier features -> 289 basis functions

2. DarcyFlowTransformer (~3.35M params, matched to 3.34M DarcyFlowModel):
   - DiT-style Transformer over 17 spectral/energy band tokens (17 x 17 = 289 PCA modes)
   - AdaLN-Zero conditioning on (time, 200-dim sensor observations)
   - 4 DiT blocks (d=256, 4 heads, FFN=384)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_DARCY = Path("/home/gcp-vm-new/workspace/cvpr2027/.cnf-gen-push-prepared/tasks/PDE_generation/neural_basis_darcy")
if str(REPO_DARCY) not in sys.path:
    sys.path.insert(0, str(REPO_DARCY))

from darcy_neural_basis import (  # noqa: E402
    N_BASIS,
    N_OBS,
    positional_features,
    sinusoidal_embedding,
)


class MultiHeadAttentionSDPA(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        # q_in: (B, Nq, D), kv_in: (B, Nk, D)
        B, Nq, D = q_in.shape
        Nk = kv_in.shape[1]
        q = self.q_proj(q_in).view(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(B, Nq, D)
        return self.out_proj(out)


class SelfAttnBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, ffn_dim: int = 192):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttentionSDPA(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class CrossAttnBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, ffn_dim: int = 192):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = MultiHeadAttentionSDPA(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q = q + self.attn(self.norm_q(q), self.norm_kv(kv))
        q = q + self.ffn(self.norm2(q))
        return q


class CoordinateBasisTransformer(nn.Module):
    """Sensor-aware Cross-Attention Transformer neural basis Phi_theta(x, y) -> R^{289}."""

    def __init__(
        self,
        obs_xy: torch.Tensor,
        n_basis: int = N_BASIS,
        dim: int = 128,
        num_heads: int = 4,
        ffn_dim: int = 192,
        n_self_layers: int = 1,
        n_cross_layers: int = 2,
        n_latents: int = 32,
        n_freq: int = 16,
        cross_freq: int = 4,
    ):
        super().__init__()
        self.n_basis = n_basis
        self.dim = dim
        self.n_freq = n_freq
        self.cross_freq = cross_freq
        feature_dim = 2 + 4 * n_freq + 4 * cross_freq * cross_freq

        self.register_buffer("obs_xy", obs_xy.clone().float())
        self.q_in = nn.Sequential(
            nn.Linear(feature_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.sensor_in = nn.Sequential(
            nn.Linear(feature_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.sensor_type_emb = nn.Parameter(torch.zeros(1, 1, dim))
        self.latent_tokens = nn.Parameter(torch.randn(1, n_latents, dim) * 0.02)

        self.self_blocks = nn.ModuleList(
            [SelfAttnBlock(dim, num_heads, ffn_dim) for _ in range(n_self_layers)]
        )
        self.cross_blocks = nn.ModuleList(
            [CrossAttnBlock(dim, num_heads, ffn_dim) for _ in range(n_cross_layers)]
        )
        self.output_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_basis)
        self.skip = nn.Linear(feature_dim, n_basis, bias=False)

        nn.init.orthogonal_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.orthogonal_(self.skip.weight)
        with torch.no_grad():
            self.skip.weight.mul_(0.25)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        q_feats = positional_features(xy, self.n_freq, self.cross_freq)
        obs_feats = positional_features(self.obs_xy, self.n_freq, self.cross_freq)

        q = self.q_in(q_feats).unsqueeze(0)  # (1, N, D)
        s = self.sensor_in(obs_feats).unsqueeze(0) + self.sensor_type_emb  # (1, 200, D)
        ctx = torch.cat([s, self.latent_tokens], dim=1)  # (1, 232, D)

        for blk in self.self_blocks:
            ctx = blk(ctx)
        for blk in self.cross_blocks:
            q = blk(q, ctx)

        q = q.squeeze(0)
        return self.head(self.output_norm(q)) + self.skip(q_feats)

    def eval_normalized_grid(self, grid_xy: torch.Tensor) -> torch.Tensor:
        P = self(grid_xy).T.double()
        return P / torch.linalg.vector_norm(P, dim=1, keepdim=True).clamp_min(1e-12)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, ffn_dim: int = 384):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = MultiHeadAttentionSDPA(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(c).chunk(6, dim=-1)
        h = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa.unsqueeze(1) * self.attn(h, h)
        h2 = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.ffn(h2)
        return x


class DarcyFlowTransformer(nn.Module):
    """DiT-style Transformer Flow Matching generator (~3.35M params, matched to 3.34M MLP)."""

    def __init__(
        self,
        dim: int = N_BASIS,
        cond_dim: int = N_OBS,
        hidden: int = 256,
        num_heads: int = 4,
        n_layers: int = 4,
        ffn_dim: int = 384,
        n_tokens: int = 17,
    ):
        super().__init__()
        assert dim % n_tokens == 0, f"dim {dim} must be divisible by n_tokens {n_tokens}"
        self.dim = dim
        self.n_tokens = n_tokens
        self.token_dim = dim // n_tokens  # 17

        self.token_in = nn.Linear(self.token_dim, hidden)
        self.pos_emb = nn.Parameter(torch.randn(1, n_tokens, hidden) * 0.02)

        self.cond_net = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.time_net = nn.Sequential(
            nn.Linear(32, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

        self.blocks = nn.ModuleList(
            [DiTBlock(hidden, num_heads=num_heads, ffn_dim=ffn_dim) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden, 2 * hidden),
        )
        self.final_head = nn.Linear(hidden, self.token_dim)

        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        nn.init.zeros_(self.final_head.weight)
        nn.init.zeros_(self.final_head.bias)

    def forward(self, coefficients: torch.Tensor, time: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B = coefficients.shape[0]
        x = coefficients.view(B, self.n_tokens, self.token_dim)
        x = self.token_in(x) + self.pos_emb
        c = self.cond_net(cond) + self.time_net(sinusoidal_embedding(time, 32))
        for blk in self.blocks:
            x = blk(x, c)
        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        x = modulate(self.final_norm(x), shift, scale)
        out = self.final_head(x)
        return out.reshape(B, self.dim)

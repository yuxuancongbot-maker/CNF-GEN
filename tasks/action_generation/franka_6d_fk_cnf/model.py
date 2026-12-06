"""DiT velocity field for normalized B-spline control tokens.

The transformer Block is the matched-capacity AdaLN-Zero block from the earlier
experiment (motion_field_icml_20261202/model/dit.py), reused verbatim; only the
condition projection (43-dim pose condition) and token count (23) change here.
"""
import math

import torch
from torch import nn


class Block(nn.Module):
    """AdaLN-Zero transformer block (reused from the earlier DiT)."""

    def __init__(self, width=176, heads=8):
        super().__init__()
        self.n1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.n2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 4), nn.GELU(approximate="tanh"), nn.Linear(width * 4, width)
        )
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)

    def forward(self, x, c):
        s1, b1, g1, s2, b2, g2 = self.mod(c).chunk(6, dim=-1)
        a = self.n1(x) * (1 + s1[:, None]) + b1[:, None]
        x = x + g1[:, None] * self.attn(a, a, a, need_weights=False)[0]
        a = self.n2(x) * (1 + s2[:, None]) + b2[:, None]
        return x + g2[:, None] * self.ff(a)


class DiT(nn.Module):
    """Conditional flow-matching velocity net over 23 control tokens."""

    def __init__(self, tokens=23, cond_dim=43, width=176, depth=6):
        super().__init__()
        self.tokens = tokens
        self.cond_dim = cond_dim
        self.in_proj = nn.Linear(7, width)
        self.pos = nn.Parameter(torch.randn(1, tokens, width) * 0.02)
        self.condition = nn.Sequential(nn.Linear(cond_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.time = nn.Sequential(nn.Linear(32, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(width, width * 2))
        self.out = nn.Linear(width, 7)
        nn.init.zeros_(self.final_mod[-1].weight)
        nn.init.zeros_(self.final_mod[-1].bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t, condition):
        freq = torch.exp(-math.log(10000) * torch.arange(16, device=x.device, dtype=x.dtype) / 15)
        phase = t[:, None] * freq[None] * 1000
        c = self.condition(condition) + self.time(torch.cat((phase.sin(), phase.cos()), dim=-1))
        x = self.in_proj(x) + self.pos
        for block in self.blocks:
            x = block(x, c)
        s, b = self.final_mod(c).chunk(2, dim=-1)
        return self.out(self.norm(x) * (1 + s[:, None]) + b[:, None])


def load_dit_from_checkpoint(ck, device):
    net = DiT(tokens=int(ck.get("tokens", 23)), cond_dim=int(ck.get("cond_dim", 43))).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return net

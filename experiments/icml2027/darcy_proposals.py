"""Frozen DiT proposals shared by the Darcy layout and timing studies."""

import h5py
import numpy as np
import torch

from darcy_neural_basis import N_BASIS, N_OBS
from icml_paths import DARCY, PDE
from models_transformer import DarcyFlowTransformer

DATA_PATH = PDE / "darcy.h5"


def gpu(values):
    return torch.as_tensor(values, device="cuda", dtype=torch.float64)


@torch.inference_mode()
def sample(*, start=9000, batch_size=50, seed=123):
    """Draw 20 proposals per field, using a separate initial noise seed per field."""
    ck = torch.load(
        DARCY / "checkpoints/mlp_basis__trans_fm.pt", map_location="cpu", weights_only=False
    )
    model = DarcyFlowTransformer(
        dim=N_BASIS, cond_dim=N_OBS, hidden=256, num_heads=4, n_layers=4,
        ffn_dim=384, n_tokens=17,
    ).cuda()
    model.load_state_dict(ck["model"])
    model.eval()
    basis, mean, std = [gpu(ck[k]) for k in ("P", "mean", "std")]
    with h5py.File(DATA_PATH, "r") as data:
        fields = gpu(data["tensor"][start:10000, 0]).reshape(10000 - start, -1)
    ix = np.asarray(ck["constraint_iy"]) * 128 + np.asarray(ck["constraint_ix"])
    assert torch.allclose(basis[:, ix].T, gpu(ck["H"]))
    anchors = fields[:, ix]
    priors = []
    for i in range(0, len(fields), batch_size):
        stop = min(i + batch_size, len(fields))
        x = torch.cat([
            torch.randn(
                20, 289, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed + j)
            )
            for j in range(i, stop)
        ])
        cond = anchors[i:stop].float().repeat_interleave(20, 0)
        for step in range(50):
            t = torch.full((len(x),), step / 50, device="cuda")
            x = x + model(x, t, cond) / 50
        priors.append((x.double() * std + mean).reshape(stop - i, 20, 289))
    return fields, ix, basis, mean, std, torch.cat(priors)


def project(prior, fields, ix, basis, scale):
    """Apply both FP64 residual corrections at the original observations."""
    h = basis[:, ix].T
    q, r = torch.linalg.qr((h * scale).T)
    c = prior
    for _ in range(2):
        gap = fields[:, None, ix] - c @ h.T
        delta = torch.linalg.solve_triangular(r.T, gap.flatten(0, 1).T, upper=False)
        c = c + (delta.T @ q.T * scale).reshape_as(c)
    return c

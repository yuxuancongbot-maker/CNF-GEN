"""Frozen implementations and data paths for the paired experiments."""

from pathlib import Path
import sys
import numpy as np
import torch
import h5py

from icml_paths import BASE, DARCY, PDE, SUITE

ROOT = Path(__file__).resolve().parent
SYS = [ROOT.parent / "burgers", ROOT.parent / "phase4"]
sys.path[:0] = list(map(str, SYS))
import run_burgers_residual_diagnosis as d  # noqa: E402
from run_burgers_neural_cnf import BurgersFlowTransformer  # noqa: E402
import run_burgers_v2_sobolev as v2  # noqa: E402
from darcy_neural_basis import anchor_indices  # noqa: E402
from models_transformer import DarcyFlowTransformer  # noqa: E402

DPATH = PDE / "darcy.h5"


def network(arch, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if arch == "mlp":
        return d.build_v3_model("mlp", "cuda")
    if arch == "sdit":
        return BurgersFlowTransformer().cuda()
    assert arch == "darcy"
    return DarcyFlowTransformer(
        dim=289,
        cond_dim=200,
        hidden=256,
        num_heads=4,
        n_layers=4,
        ffn_dim=384,
        n_tokens=17,
    ).cuda()


def neural(seed, work):
    basis = d.load_basis_v3()
    ti, xi = basis["t_idx"], basis["x_idx"]
    path = work / "burgers_v2_sobolev_pca.npz"
    if not path.exists():
        values = v2.train_sobolev_basis(ti, xi, work, steps=1500, seed=seed)
        assert values[-1]["rank_H"] == 1000
        return values[3:7]
    with np.load(path) as f:
        c, b, e = d.project_train_9000(f["Phi_orth"], f["Psi_orth"], ti, xi)
        return f["H_pca"], c @ f["U_pca"], b, e


def spline():
    basis = d.load_basis_v3()
    ti, xi = basis["t_idx"], basis["x_idx"]
    return d.attr02.build_adaptive_tensor_bspline_basis(
        ti, xi, lambda p, t: d.project_train_9000(p, t, ti, xi)
    )


def darcy():
    ix, iy = anchor_indices(128)
    with np.load(BASE / "mlp_289_pca.npz") as ref:
        p = np.ascontiguousarray(ref["P_pca"], dtype=float)
    with h5py.File(DPATH, "r") as f:
        u = f["tensor"][:9000, 0].astype(float)
    x = u.reshape(9000, -1)
    return (
        p[:, iy * 128 + ix].T,
        x @ p.T,
        u[:, iy, ix].astype(np.float32),
        np.sum(x**2, 1),
    ), dict(P=p, H=p[:, iy * 128 + ix].T, constraint_ix=ix, constraint_iy=iy)

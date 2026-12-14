#!/usr/bin/env python3
"""Stage 1: Train sensor-aware Cross-Attention Transformer 289 basis + train-only PCA alignment."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn

ARCHIVE_ROOT = Path(
    os.environ.get("GCNF_ARCHIVE_ROOT", Path(__file__).resolve().parents[3] / "datasets/cvpr2027")
).expanduser().resolve()
WORK_DIR = ARCHIVE_ROOT / ".tools/darcy-transformer-ablation-20261201"
SOURCE_DIR = Path(__file__).resolve().parent
REPO_DARCY = SOURCE_DIR.parent / "neural_basis_darcy"
for p in (SOURCE_DIR, REPO_DARCY):
    if sys.path[:1] != [str(p)]:
        sys.path.insert(0, str(p))

from darcy_neural_basis import (  # noqa: E402
    GRID_N,
    N_BASIS,
    N_OBS,
    anchor_indices,
    basis_diagnostics,
    exact_cnf_kkt_loss,
    grid_coordinates,
    pca_align_basis,
    true_constrained_lower_bound,
)
from models_transformer import CoordinateBasisTransformer  # noqa: E402

DATA_PATH = ARCHIVE_ROOT / ".tools/pde-repro-e551b35/datasets/pde/darcy.h5"


def main():
    out_dir = WORK_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    seed = 211
    n_train, n_test = 9000, 1000
    steps, batch = 3000, 128

    torch.manual_seed(seed)
    np.random.seed(seed)

    with h5py.File(DATA_PATH, "r") as f:
        u_train = f["tensor"][:n_train, 0].astype(np.float64)
        u_test = f["tensor"][n_train : n_train + n_test, 0].astype(np.float64)

    u_train_flat = u_train.reshape(n_train, -1)
    u_test_flat = u_test.reshape(n_test, -1)
    ix, iy = anchor_indices(GRID_N)
    obs_flat_np = iy * GRID_N + ix
    obs_flat = torch.tensor(obs_flat_np, dtype=torch.long, device=device)

    grid_xy_np = grid_coordinates(GRID_N)
    grid_xy = torch.tensor(grid_xy_np, dtype=torch.float32, device=device)
    obs_xy = grid_xy[obs_flat]
    u_gpu = torch.tensor(u_train_flat, dtype=torch.float64, device=device)

    model = CoordinateBasisTransformer(obs_xy=obs_xy, n_basis=N_BASIS).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CoordinateBasisTransformer params: {n_params:,} ({n_params/1e6:.3f}M) on {device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    eye_h = torch.eye(N_OBS, dtype=torch.float64, device=device)
    eye_g = torch.eye(N_BASIS, dtype=torch.float64, device=device)

    model.train()
    t0 = time.time()
    for step in range(steps + 1):
        idx = torch.randint(0, n_train, (batch,), generator=gen).to(device)
        u_batch = u_gpu[idx]
        P = model.eval_normalized_grid(grid_xy)
        H = P[:, obs_flat].T
        constrained, unconstrained, gram = exact_cnf_kkt_loss(P, H, u_batch, obs_flat)

        chol_h = torch.linalg.cholesky(H @ H.T + 1e-4 * eye_h)
        cond_reg = torch.cholesky_solve(eye_h, chol_h).diagonal().mean()
        gram_reg = ((gram - eye_g) ** 2).sum() / N_BASIS
        loss = constrained + 0.1 * unconstrained + 1e-4 * cond_reg + 1e-4 * gram_reg

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 200 == 0 or step == steps:
            with torch.no_grad():
                diag = basis_diagnostics(P.detach().cpu().numpy(), obs_flat_np)
            print(
                f"step {step:4d}  constrained={constrained.item():.5e}  "
                f"unconstrained={unconstrained.item():.5e}  "
                f"rank(H)={diag['rank_H']}/{N_OBS}  cond(H)={diag['cond_H']:.3f}  "
                f"{time.time()-t0:.1f}s",
                flush=True,
            )

    model.eval()
    with torch.no_grad():
        P_raw = model.eval_normalized_grid(grid_xy).cpu().numpy()

    P_pca, U_pca = pca_align_basis(P_raw, u_train_flat)
    diag_pca = basis_diagnostics(P_pca, obs_flat_np)
    bound_raw = true_constrained_lower_bound(P_raw, u_test_flat, obs_flat_np)
    bound_pca = true_constrained_lower_bound(P_pca, u_test_flat, obs_flat_np)
    invariance_diff = abs(bound_raw["full_rel_mse"] - bound_pca["full_rel_mse"])

    print("\n=== Frozen Trans-289-PCA Diagnostic (1000 held-out test fields) ===", flush=True)
    print(f"H: rank={diag_pca['rank_H']}/{N_OBS}, sigma_min={diag_pca['sigma_min_H']:.4f}, cond(H)={diag_pca['cond_H']:.4f}")
    print(
        f"True constrained lower bound: full={bound_pca['full_rel_mse']:.6e}  "
        f"unobs={bound_pca['unobs_rel_mse']:.6e}  obs_max={bound_pca['obs_max_abs']:.3e}  "
        f"pca_invariance_diff={invariance_diff:.3e}",
        flush=True,
    )

    torch.save(
        {
            "model": model.state_dict(),
            "n_basis": N_BASIS,
            "steps": steps,
            "seed": seed,
            "n_params": n_params,
        },
        out_dir / "trans_289_basis.pt",
    )
    np.savez(
        out_dir / "trans_289_pca.npz",
        P_raw=P_raw,
        P_pca=P_pca,
        U_pca=U_pca,
        ix=ix,
        iy=iy,
    )
    summary = {
        "n_params": n_params,
        "diagnostics": diag_pca,
        "true_constrained_lower_bound_test": bound_pca,
        "pca_invariance_diff": invariance_diff,
        "elapsed_sec": time.time() - t0,
    }
    (out_dir / "trans_basis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved Transformer basis artifacts to {out_dir}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage 2 & 3: Complete 2x2 ablation (MLP vs Transformer Basis x MLP vs Transformer FM)."""
from __future__ import annotations

import json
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
WORK_DIR = ARCHIVE_ROOT / ".tools/darcy-transformer-ablation-20261201"
SOURCE_DIR = Path(__file__).resolve().parent
REPO_DARCY = SOURCE_DIR.parent / "neural_basis_darcy"
for p in (SOURCE_DIR, REPO_DARCY):
    if sys.path[:1] != [str(p)]:
        sys.path.insert(0, str(p))

from darcy_neural_basis import (  # noqa: E402
    DarcyFlowModel,
    GRID_N,
    N_BASIS,
    N_OBS,
    anchor_indices,
    basis_diagnostics,
    darcy_divergence,
    project_standardized,
    steady_pde_residual_rms,
    true_constrained_lower_bound,
)
from models_transformer import DarcyFlowTransformer  # noqa: E402

DATA_PATH = ARCHIVE_ROOT / ".tools/pde-repro-e551b35/datasets/pde/darcy.h5"
BASE_SUITE = ARCHIVE_ROOT / ".tools/darcy-neural-basis-20261124/pca_std_suite"
MLP_BASIS_NPZ = BASE_SUITE / "mlp_289_pca.npz"
MLP_BASE_CKPT = BASE_SUITE / "checkpoints/mlp_289_pca_std_cnf_fm.pt"
TRANS_BASIS_NPZ = WORK_DIR / "outputs/trans_289_pca.npz"


def build_fm_model(fm_type: str, device: str) -> nn.Module:
    if fm_type == "mlp":
        return DarcyFlowModel(dim=N_BASIS, cond_dim=N_OBS, hidden=512).to(device)
    if fm_type == "transformer":
        return DarcyFlowTransformer(dim=N_BASIS, cond_dim=N_OBS, hidden=256, num_heads=4, n_layers=4, ffn_dim=384, n_tokens=17).to(device)
    raise ValueError(fm_type)


def train_one_fm(
    name: str,
    basis_npz: Path,
    fm_type: str,
    u_train: np.ndarray,
    u_train_flat: np.ndarray,
    ix: np.ndarray,
    iy: np.ndarray,
    out_ckpt: Path,
    device: str = "cuda",
    steps: int = 30000,
    batch: int = 128,
    seed: int = 211,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    obs_flat = iy * GRID_N + ix

    with np.load(basis_npz, allow_pickle=False) as d:
        P = np.ascontiguousarray(d["P_pca"], dtype=np.float64)

    diag = basis_diagnostics(P, obs_flat)
    print(f"\n=== Training {name} (fm={fm_type}, cond_H={diag['cond_H']:.3f}) ===", flush=True)

    C = u_train_flat @ P.T
    mean = C.mean(axis=0)
    std = C.std(axis=0).clip(1e-6)
    X_norm = ((C - mean) / std).astype(np.float32)
    b = u_train[:, iy, ix].astype(np.float32)
    energy = np.sum(u_train_flat ** 2, axis=1)

    H = P[:, obs_flat].T
    H_z = H * std[None, :]
    Y = b.astype(np.float64) - H @ mean

    X_t = torch.tensor(X_norm, dtype=torch.float32, device=device)
    B_t = torch.tensor(b, dtype=torch.float32, device=device)
    C_t = torch.tensor(C, dtype=torch.float64, device=device)
    E_t = torch.tensor(np.maximum(energy, 1e-30), dtype=torch.float64, device=device)
    mean32 = torch.tensor(mean, dtype=torch.float32, device=device)
    std32 = torch.tensor(std, dtype=torch.float32, device=device)
    mean64 = torch.tensor(mean, dtype=torch.float64, device=device)
    std64 = torch.tensor(std, dtype=torch.float64, device=device)
    H32 = torch.tensor(H, dtype=torch.float32, device=device)
    H_z_t = torch.tensor(H_z, dtype=torch.float64, device=device)
    Y_t = torch.tensor(Y, dtype=torch.float64, device=device)
    Q_std, R_std = torch.linalg.qr(H_z_t.T)

    model = build_fm_model(fm_type, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] params={n_params:,} ({n_params/1e6:.2f}M)", flush=True)

    lr = 1e-3 if fm_type == "mlp" else 5e-4
    eta_min = 5e-5 if fm_type == "mlp" else 2e-5
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=eta_min)
    gen_idx = torch.Generator(device="cpu").manual_seed(seed + 1)
    gen_dev = torch.Generator(device=device).manual_seed(seed + 2)

    model.train()
    t0 = time.time()
    n_train = u_train.shape[0]
    for step in range(steps):
        idx = torch.randint(0, n_train, (batch,), generator=gen_idx).to(device)
        target = X_t[idx]
        noise = torch.randn(target.shape, generator=gen_dev, device=device)
        t = torch.rand(batch, generator=gen_dev, device=device)

        interp = (1.0 - t[:, None]) * noise + t[:, None] * target
        velocity = target - noise
        pred = model(interp, t, B_t[idx])
        flow = F.mse_loss(pred, velocity)
        clean_z = interp + (1.0 - t[:, None]) * pred

        physical = clean_z * std32 + mean32
        soft = F.mse_loss(physical @ H32.T, B_t[idx])

        z_proj, res = project_standardized(clean_z, Y_t[idx], Q_std, R_std, H_z_t)
        c_proj = z_proj * std64 + mean64
        geom = (((c_proj - C_t[idx]) ** 2).sum(dim=1) / E_t[idx]).mean()
        loss = flow + 20.0 * soft + 1.0 * geom

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 5000 == 0 or step == steps - 1:
            print(
                f"[{name}] step {step:5d}  flow={flow.item():.5f}  "
                f"soft={soft.item():.3e}  geom={geom.item():.3e}  "
                f"proj_res={res.detach().abs().max().item():.2e}  {time.time()-t0:.1f}s",
                flush=True,
            )

    elapsed = time.time() - t0
    torch.save(
        {
            "name": name,
            "fm_type": fm_type,
            "model": model.state_dict(),
            "P": P,
            "mean": mean,
            "std": std,
            "H": H,
            "constraint_ix": ix,
            "constraint_iy": iy,
            "N_BASIS": N_BASIS,
            "cond_dim": N_OBS,
            "steps": steps,
            "seed": seed,
            "n_params": n_params,
            "train_elapsed_sec": elapsed,
        },
        out_ckpt,
    )
    print(f"Saved {out_ckpt} ({elapsed:.1f}s)", flush=True)
    return {"n_params": n_params, "train_elapsed_sec": elapsed, "basis_diag": diag}


def eval_one_fm(
    name: str,
    ckpt_path: Path,
    basis_npz: Path,
    fm_type: str,
    p_test: np.ndarray,
    nu_test: np.ndarray,
    device: str = "cuda",
    n_samples: int = 20,
    euler_steps: int = 50,
    seed: int = 123,
) -> Tuple[Dict, np.ndarray]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_fm_model(fm_type, device)
    model.load_state_dict(ck["model"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    if "P" in ck:
        P = np.asarray(ck["P"], dtype=np.float64)
    else:
        with np.load(basis_npz, allow_pickle=False) as d:
            P = np.ascontiguousarray(d["P_pca"], dtype=np.float64)

    mean64 = np.asarray(ck["mean"], dtype=np.float64)
    std64 = np.asarray(ck["std"], dtype=np.float64)
    H64 = np.asarray(ck["H"], dtype=np.float64)
    ix = np.asarray(ck["constraint_ix"], dtype=np.int64)
    iy = np.asarray(ck["constraint_iy"], dtype=np.int64)
    obs_flat = iy * GRID_N + ix
    unobs_mask = np.ones(GRID_N * GRID_N, dtype=bool)
    unobs_mask[obs_flat] = False

    mean32 = torch.tensor(mean64, dtype=torch.float32, device=device)
    std32 = torch.tensor(std64, dtype=torch.float32, device=device)
    mean64_t = torch.tensor(mean64, dtype=torch.float64, device=device)
    std64_t = torch.tensor(std64, dtype=torch.float64, device=device)
    H64_t = torch.tensor(H64, dtype=torch.float64, device=device)
    H_z_t = torch.tensor(H64 * std64[None, :], dtype=torch.float64, device=device)
    Q_std, R_std = torch.linalg.qr(H_z_t.T)

    n_test = p_test.shape[0]
    bound = true_constrained_lower_bound(P, p_test.reshape(n_test, -1), obs_flat)
    diag = basis_diagnostics(P, obs_flat)
    arms = ("noproj", "std_proj", "zero_prior_std_proj")
    metrics = {
        a: {k: [] for k in ("full_rel_mse", "unobs_rel_mse", "obs_max_f32", "solve_max_fp64", "div_norm", "darcy_div", "pde_rel_rms")}
        for a in arms
    }
    pair_a, pair_b = np.triu_indices(n_samples, k=1)
    t0 = time.time()

    print(f"\n=== Evaluating {name} on {n_test} held-out fields ===", flush=True)
    for i in range(n_test):
        p_gt = p_test[i]
        nu_i = nu_test[i]
        gt_flat = p_gt.ravel()
        e_full = float(np.sum(gt_flat ** 2))
        e_unobs = float(np.sum(gt_flat[unobs_mask] ** 2))
        gt_rms_unobs = float(np.sqrt(np.mean(gt_flat[unobs_mask] ** 2)))
        gt_div = darcy_divergence(p_gt, nu_i)
        gt_div_norm = float(np.linalg.norm(gt_div))

        b64 = p_gt[iy, ix]
        y_t = torch.tensor(b64 - H64 @ mean64, dtype=torch.float64, device=device)
        b_t = torch.tensor(b64, dtype=torch.float64, device=device)
        cond = torch.tensor(b64.astype(np.float32), device=device).unsqueeze(0).repeat(n_samples, 1)

        gen = torch.Generator(device=device).manual_seed(seed + i)
        x0 = torch.randn(n_samples, N_BASIS, generator=gen, device=device)

        with torch.no_grad():
            x_np = x0.clone()
            x_sp = x0.clone()
            for s in range(euler_steps):
                t = torch.full((n_samples,), s / euler_steps, device=device)
                x_np = x_np + model(x_np, t, cond) / euler_steps
                x_sp = x_sp + model(x_sp, t, cond) / euler_steps
                z_sp, _ = project_standardized(x_sp, y_t, Q_std, R_std, H_z_t)
                x_sp = z_sp.float()
            z_sp, _ = project_standardized(x_sp, y_t, Q_std, R_std, H_z_t)

            z_zero, _ = project_standardized(
                torch.zeros(1, N_BASIS, device=device), y_t, Q_std, R_std, H_z_t
            )
            z_zero = z_zero.repeat(n_samples, 1)

        states = {
            "noproj": (x_np, None),
            "std_proj": (z_sp.float(), z_sp),
            "zero_prior_std_proj": (z_zero.float(), z_zero),
        }
        for arm, (z_f32, z_f64) in states.items():
            c_phys = (z_f32 * std32 + mean32).cpu().numpy().astype(np.float64)
            fields = (c_phys @ P).reshape(n_samples, GRID_N, GRID_N)
            f_flat = fields.reshape(n_samples, -1)
            err2 = (f_flat - gt_flat[None]) ** 2
            full = float(np.mean(err2.sum(axis=1) / e_full))
            unobs = float(np.mean(err2[:, unobs_mask].sum(axis=1) / e_unobs))
            obs_f32 = float(np.mean(np.max(np.abs(c_phys @ H64.T - b64[None]), axis=1)))
            if z_f64 is not None:
                c64 = z_f64 * std64_t + mean64_t
                solve_fp64 = float((c64 @ H64_t.T - b_t[None]).abs().max(dim=1).values.mean().item())
            else:
                solve_fp64 = float("nan")

            unobs_f = f_flat[:, unobs_mask]
            div_rms = float(np.mean(np.sqrt(np.mean((unobs_f[pair_a] - unobs_f[pair_b]) ** 2, axis=1))))
            div_pred = darcy_divergence(fields, nu_i)
            darcy_err = float(np.mean(np.linalg.norm(div_pred - gt_div[None], axis=(1, 2)) / gt_div_norm))
            _, pde_rel = steady_pde_residual_rms(fields, nu_i)

            metrics[arm]["full_rel_mse"].append(full)
            metrics[arm]["unobs_rel_mse"].append(unobs)
            metrics[arm]["obs_max_f32"].append(obs_f32)
            metrics[arm]["solve_max_fp64"].append(solve_fp64)
            metrics[arm]["div_norm"].append(div_rms / gt_rms_unobs)
            metrics[arm]["darcy_div"].append(darcy_err)
            metrics[arm]["pde_rel_rms"].append(float(np.mean(pde_rel)))

        if (i + 1) % 250 == 0 or i + 1 == n_test:
            print(
                f"  [{name}] {i+1}/{n_test}  std_proj_full={np.mean(metrics['std_proj']['full_rel_mse']):.5e}  "
                f"unobs={np.mean(metrics['std_proj']['unobs_rel_mse']):.5e}  ({time.time()-t0:.1f}s)",
                flush=True,
            )

    summary = {
        "name": name,
        "fm_type": fm_type,
        "fm_params": n_params,
        "basis_diag": diag,
        "true_constrained_lower_bound": bound,
        "arms": {
            arm: {k: float(np.nanmean(v)) for k, v in vals.items()}
            for arm, vals in metrics.items()
        },
        "eval_elapsed_sec": time.time() - t0,
    }
    return summary, np.asarray(metrics["std_proj"]["full_rel_mse"], dtype=np.float64)


def main():
    ckpt_dir = WORK_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    with h5py.File(DATA_PATH, "r") as f:
        u_train = f["tensor"][:9000, 0].astype(np.float64)
        p_test = f["tensor"][9000:10000, 0].astype(np.float64)
        nu_test = f["nu"][9000:10000].astype(np.float64)
    u_train_flat = u_train.reshape(9000, -1)
    ix, iy = anchor_indices(GRID_N)

    # Train 3 new arms
    train_specs = [
        ("mlp_basis__trans_fm", MLP_BASIS_NPZ, "transformer", ckpt_dir / "mlp_basis__trans_fm.pt"),
        ("trans_basis__mlp_fm", TRANS_BASIS_NPZ, "mlp", ckpt_dir / "trans_basis__mlp_fm.pt"),
        ("trans_basis__trans_fm", TRANS_BASIS_NPZ, "transformer", ckpt_dir / "trans_basis__trans_fm.pt"),
    ]
    for name, bnpz, fm_type, out_ckpt in train_specs:
        if not out_ckpt.exists():
            train_one_fm(name, bnpz, fm_type, u_train, u_train_flat, ix, iy, out_ckpt, device=device)

    # Evaluate all 4 cells of the 2x2 matrix identically
    eval_specs = [
        ("mlp_basis__mlp_fm", MLP_BASE_CKPT, MLP_BASIS_NPZ, "mlp"),
        ("mlp_basis__trans_fm", ckpt_dir / "mlp_basis__trans_fm.pt", MLP_BASIS_NPZ, "transformer"),
        ("trans_basis__mlp_fm", ckpt_dir / "trans_basis__mlp_fm.pt", TRANS_BASIS_NPZ, "mlp"),
        ("trans_basis__trans_fm", ckpt_dir / "trans_basis__trans_fm.pt", TRANS_BASIS_NPZ, "transformer"),
    ]
    results = {}
    per_field = {}
    for name, ckpt, bnpz, fm_type in eval_specs:
        res, pf = eval_one_fm(name, ckpt, bnpz, fm_type, p_test, nu_test, device=device)
        results[name] = res
        per_field[name] = pf

    base_pf = per_field["mlp_basis__mlp_fm"]
    for name, pf in per_field.items():
        if name != "mlp_basis__mlp_fm":
            wins = int(np.sum(pf < base_pf))
            ratio = float(np.mean(pf) / np.mean(base_pf))
            results[name]["vs_mlp_mlp"] = {
                "wins_out_of_1000": wins,
                "full_rel_mse_ratio": ratio,
                "delta_pct": (ratio - 1.0) * 100.0,
            }

    out_json = WORK_DIR / "outputs/ablation_2x2_summary.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print("\n================ 2x2 ABLATION SUMMARY ================", flush=True)
    for name, res in results.items():
        sp = res["arms"]["std_proj"]
        np_arm = res["arms"]["noproj"]
        zp = res["arms"]["zero_prior_std_proj"]
        bd = res["true_constrained_lower_bound"]["full_rel_mse"]
        ch = res["basis_diag"]["cond_H"]
        extra = ""
        if "vs_mlp_mlp" in res:
            v = res["vs_mlp_mlp"]
            extra = f" | vs MLP+MLP: {v['delta_pct']:+.2f}% ({v['wins_out_of_1000']}/1000 wins)"
        print(
            f"{name:22s} | condH={ch:5.2f} | bound={bd:.4e} | "
            f"noproj={np_arm['full_rel_mse']:.4e} | std_proj={sp['full_rel_mse']:.4e} "
            f"(unobs={sp['unobs_rel_mse']:.4e}, div={sp['div_norm']*100:.2f}%, fp64={sp['solve_max_fp64']:.2e}) | "
            f"zero_prior={zp['full_rel_mse']:.4e}{extra}",
            flush=True,
        )
    print(f"\nSaved full summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()

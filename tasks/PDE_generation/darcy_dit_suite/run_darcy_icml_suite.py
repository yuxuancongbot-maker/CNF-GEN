#!/usr/bin/env python3
"""ICML 2027 Darcy Hardening Suite:
1. 3-seed reproducibility (seeds 211, 212, 213) for:
   - MLP-289-PCA + DiT Trans-FM  (reuses seed 211 ckpt from darcy-transformer-ablation-20261201)
   - Trans-289-PCA + DiT Trans-FM (reuses seed 211 ckpt from darcy-transformer-ablation-20261201)
2. Training-objective & Algorithm 1 vs Algorithm 2 disentanglement on MLP-289-PCA + DiT Trans-FM (seed 211):
   - Flow-Only DiT (soft=0, geom=0): eval noproj vs Alg. 2 (std_proj)
   - Soft-Penalty DiT (soft=20, geom=0): eval noproj (Soft-Only) vs Alg. 2 (Soft + Infer CNF)
   - Hybrid-CNF DiT (soft=20, geom=1, Alg. 1+2): eval noproj vs Alg. 1+2 (std_proj)
3. Fast exact batched GPU evaluation (bit-exact per-field RNG seeds 123+i) + 10,000-resample paired bootstrap CIs.
"""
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
WORK_DIR = ARCHIVE_ROOT / ".tools/darcy-icml-suite-20261201"
ABL_DIR = ARCHIVE_ROOT / ".tools/darcy-transformer-ablation-20261201"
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
    darcy_divergence,
    project_standardized,
    steady_pde_residual_rms,
    true_constrained_lower_bound,
)
from models_transformer import DarcyFlowTransformer  # noqa: E402

DATA_PATH = ARCHIVE_ROOT / ".tools/pde-repro-e551b35/datasets/pde/darcy.h5"
BASE_SUITE = ARCHIVE_ROOT / ".tools/darcy-neural-basis-20261124/pca_std_suite"
MLP_BASIS_NPZ = BASE_SUITE / "mlp_289_pca.npz"
TRANS_BASIS_NPZ = ABL_DIR / "outputs/trans_289_pca.npz"


def train_dit_variant(
    name: str,
    basis_npz: Path,
    u_train: np.ndarray,
    u_train_flat: np.ndarray,
    ix: np.ndarray,
    iy: np.ndarray,
    out_ckpt: Path,
    soft_weight: float = 20.0,
    geom_weight: float = 1.0,
    seed: int = 211,
    steps: int = 30000,
    batch: int = 128,
    device: str = "cuda",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    obs_flat = iy * GRID_N + ix

    with np.load(basis_npz, allow_pickle=False) as d:
        P = np.ascontiguousarray(d["P_pca"], dtype=np.float64)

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

    model = DarcyFlowTransformer(dim=N_BASIS, cond_dim=N_OBS, hidden=256, num_heads=4, n_layers=4, ffn_dim=384, n_tokens=17).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=2e-5)
    gen_idx = torch.Generator(device="cpu").manual_seed(seed + 1)
    gen_dev = torch.Generator(device=device).manual_seed(seed + 2)

    print(f"\n=== Training {name} (seed={seed}, soft={soft_weight}, geom={geom_weight}) ===", flush=True)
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
        loss = flow

        soft_val = 0.0
        geom_val = 0.0
        if soft_weight > 0.0 or geom_weight > 0.0:
            clean_z = interp + (1.0 - t[:, None]) * pred
            if soft_weight > 0.0:
                physical = clean_z * std32 + mean32
                soft = F.mse_loss(physical @ H32.T, B_t[idx])
                loss = loss + soft_weight * soft
                soft_val = soft.item()
            if geom_weight > 0.0:
                z_proj, _ = project_standardized(clean_z, Y_t[idx], Q_std, R_std, H_z_t)
                c_proj = z_proj * std64 + mean64
                geom = (((c_proj - C_t[idx]) ** 2).sum(dim=1) / E_t[idx]).mean()
                loss = loss + geom_weight * geom
                geom_val = geom.item()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 10000 == 0 or step == steps - 1:
            print(
                f"  [{name}] step {step:5d}  flow={flow.item():.5f}  soft={soft_val:.2e}  "
                f"geom={geom_val:.2e}  ({time.time()-t0:.1f}s)",
                flush=True,
            )

    elapsed = time.time() - t0
    torch.save(
        {
            "name": name,
            "fm_type": "transformer",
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
            "soft_weight": soft_weight,
            "geom_weight": geom_weight,
            "train_elapsed_sec": elapsed,
        },
        out_ckpt,
    )
    print(f"Saved {out_ckpt} ({elapsed:.1f}s)", flush=True)


def eval_dit_fast(
    name: str,
    ckpt_path: Path,
    p_test: np.ndarray,
    nu_test: np.ndarray,
    device: str = "cuda",
    n_samples: int = 20,
    euler_steps: int = 50,
    seed: int = 123,
    field_batch: int = 25,
) -> Tuple[Dict, Dict[str, np.ndarray]]:
    """Fast field-batched GPU evaluation with exact per-field RNG seeds (123 + i)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DarcyFlowTransformer(dim=N_BASIS, cond_dim=N_OBS, hidden=256, num_heads=4, n_layers=4, ffn_dim=384, n_tokens=17).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    P = np.asarray(ck["P"], dtype=np.float64)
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
    arms = ("noproj", "std_proj")
    metrics = {
        a: {k: [] for k in ("full_rel_mse", "unobs_rel_mse", "obs_max_f32", "solve_max_fp64", "div_norm", "darcy_div", "pde_rel_rms")}
        for a in arms
    }
    pair_a, pair_b = np.triu_indices(n_samples, k=1)
    t0 = time.time()

    for start in range(0, n_test, field_batch):
        end = min(start + field_batch, n_test)
        fb = end - start
        b64_batch = p_test[start:end, iy, ix]  # (fb, 200)
        y_batch = torch.tensor(b64_batch - (H64 @ mean64)[None, :], dtype=torch.float64, device=device)  # (fb, 200)
        y_rep = y_batch.repeat_interleave(n_samples, dim=0)  # (fb*S, 200)
        cond_rep = torch.tensor(b64_batch.astype(np.float32), device=device).repeat_interleave(n_samples, dim=0)

        x0_list = []
        for idx_f in range(start, end):
            gen = torch.Generator(device=device).manual_seed(seed + idx_f)
            x0_list.append(torch.randn(n_samples, N_BASIS, generator=gen, device=device))
        x0 = torch.cat(x0_list, dim=0)  # (fb*S, 289)

        with torch.no_grad():
            x_np = x0.clone()
            x_sp = x0.clone()
            for s in range(euler_steps):
                t = torch.full((fb * n_samples,), s / euler_steps, device=device)
                x_np = x_np + model(x_np, t, cond_rep) / euler_steps
                x_sp = x_sp + model(x_sp, t, cond_rep) / euler_steps
                z_sp, _ = project_standardized(x_sp, y_rep, Q_std, R_std, H_z_t)
                x_sp = z_sp.float()
            z_sp, _ = project_standardized(x_sp, y_rep, Q_std, R_std, H_z_t)

        # Compute FP64 solve residuals on GPU
        c64_sp = z_sp * std64_t + mean64_t
        b_rep = torch.tensor(b64_batch, dtype=torch.float64, device=device).repeat_interleave(n_samples, dim=0)
        res_fp64_all = (c64_sp @ H64_t.T - b_rep).abs().max(dim=1).values.view(fb, n_samples).mean(dim=1).cpu().numpy()

        c_np_all = (x_np * std32 + mean32).cpu().numpy().astype(np.float64).reshape(fb, n_samples, N_BASIS)
        c_sp_all = (z_sp.float() * std32 + mean32).cpu().numpy().astype(np.float64).reshape(fb, n_samples, N_BASIS)

        for local_i in range(fb):
            i = start + local_i
            p_gt = p_test[i]
            nu_i = nu_test[i]
            gt_flat = p_gt.ravel()
            e_full = float(np.sum(gt_flat ** 2))
            e_unobs = float(np.sum(gt_flat[unobs_mask] ** 2))
            gt_rms_unobs = float(np.sqrt(np.mean(gt_flat[unobs_mask] ** 2)))
            gt_div = darcy_divergence(p_gt, nu_i)
            gt_div_norm = float(np.linalg.norm(gt_div))
            b64 = b64_batch[local_i]

            for arm, c_phys, solve_fp64 in (
                ("noproj", c_np_all[local_i], float("nan")),
                ("std_proj", c_sp_all[local_i], float(res_fp64_all[local_i])),
            ):
                fields = (c_phys @ P).reshape(n_samples, GRID_N, GRID_N)
                f_flat = fields.reshape(n_samples, -1)
                err2 = (f_flat - gt_flat[None]) ** 2
                full = float(np.mean(err2.sum(axis=1) / e_full))
                unobs = float(np.mean(err2[:, unobs_mask].sum(axis=1) / e_unobs))
                obs_f32 = float(np.mean(np.max(np.abs(c_phys @ H64.T - b64[None]), axis=1)))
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

    elapsed = time.time() - t0
    summary = {
        "name": name,
        "arms": {arm: {k: float(np.nanmean(v)) for k, v in vals.items()} for arm, vals in metrics.items()},
        "eval_elapsed_sec": elapsed,
    }
    sp = summary["arms"]["std_proj"]
    np_a = summary["arms"]["noproj"]
    print(
        f"  [{name:28s}] ({elapsed:5.1f}s) | noproj={np_a['full_rel_mse']:.4e} (obs={np_a['obs_max_f32']:.2e}) | "
        f"std_proj={sp['full_rel_mse']:.4e} (unobs={sp['unobs_rel_mse']:.4e}, div={sp['div_norm']*100:.2f}%, "
        f"darcy_div={sp['darcy_div']:.2f}, pde={sp['pde_rel_rms']:.1f}, fp64={sp['solve_max_fp64']:.2e})",
        flush=True,
    )
    per_field = {
        "noproj_full": np.asarray(metrics["noproj"]["full_rel_mse"], dtype=np.float64),
        "std_proj_full": np.asarray(metrics["std_proj"]["full_rel_mse"], dtype=np.float64),
    }
    return summary, per_field


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 2027) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    diff = a - b
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci95_lo": float(np.percentile(means, 2.5)),
        "ci95_hi": float(np.percentile(means, 97.5)),
        "wins_a_lt_b": int(np.sum(a < b)),
        "ratio_a_over_b": float(a.mean() / b.mean()),
    }


def main():
    ckpt_dir = WORK_DIR / "checkpoints"
    out_dir = WORK_DIR / "outputs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(DATA_PATH, "r") as f:
        u_train = f["tensor"][:9000, 0].astype(np.float64)
        p_test = f["tensor"][9000:10000, 0].astype(np.float64)
        nu_test = f["nu"][9000:10000].astype(np.float64)
    u_train_flat = u_train.reshape(9000, -1)
    ix, iy = anchor_indices(GRID_N)

    # 6 new trainings (3-seed + Flow-Only + Soft-Only/Alg.2)
    train_jobs = [
        ("mlp_dit_flow_only_s211", MLP_BASIS_NPZ, 0.0, 0.0, 211),
        ("mlp_dit_soft_only_s211", MLP_BASIS_NPZ, 20.0, 0.0, 211),
        ("mlp_dit_hybrid_s212", MLP_BASIS_NPZ, 20.0, 1.0, 212),
        ("mlp_dit_hybrid_s213", MLP_BASIS_NPZ, 20.0, 1.0, 213),
        ("trans_dit_hybrid_s212", TRANS_BASIS_NPZ, 20.0, 1.0, 212),
        ("trans_dit_hybrid_s213", TRANS_BASIS_NPZ, 20.0, 1.0, 213),
    ]
    for name, bnpz, sw, gw, sd in train_jobs:
        out_ckpt = ckpt_dir / f"{name}.pt"
        if not out_ckpt.exists():
            train_dit_variant(name, bnpz, u_train, u_train_flat, ix, iy, out_ckpt, soft_weight=sw, geom_weight=gw, seed=sd)

    # Evaluate all 8 checkpoints (including reused seed 211 hybrid checkpoints) with exact batched evaluator
    eval_jobs = [
        ("mlp_dit_flow_only_s211", ckpt_dir / "mlp_dit_flow_only_s211.pt"),
        ("mlp_dit_soft_only_s211", ckpt_dir / "mlp_dit_soft_only_s211.pt"),
        ("mlp_dit_hybrid_s211", ABL_DIR / "checkpoints/mlp_basis__trans_fm.pt"),
        ("mlp_dit_hybrid_s212", ckpt_dir / "mlp_dit_hybrid_s212.pt"),
        ("mlp_dit_hybrid_s213", ckpt_dir / "mlp_dit_hybrid_s213.pt"),
        ("trans_dit_hybrid_s211", ABL_DIR / "checkpoints/trans_basis__trans_fm.pt"),
        ("trans_dit_hybrid_s212", ckpt_dir / "trans_dit_hybrid_s212.pt"),
        ("trans_dit_hybrid_s213", ckpt_dir / "trans_dit_hybrid_s213.pt"),
    ]
    print("\n================ FAST EXACT 1000-FIELD EVALUATION ================", flush=True)
    results = {}
    pf_map = {}
    for name, ckpt in eval_jobs:
        res, pf = eval_dit_fast(name, ckpt, p_test, nu_test)
        results[name] = res
        pf_map[name] = pf

    # Compute 3-seed mean +/- std and paired bootstrap contrasts
    def agg_seeds(prefix):
        keys = [f"{prefix}_s211", f"{prefix}_s212", f"{prefix}_s213"]
        out = {}
        for metric in ("full_rel_mse", "unobs_rel_mse", "div_norm", "darcy_div", "pde_rel_rms", "solve_max_fp64"):
            vals = [results[k]["arms"]["std_proj"][metric] for k in keys]
            out[metric] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "per_seed": vals}
        np_vals = [results[k]["arms"]["noproj"]["full_rel_mse"] for k in keys]
        out["noproj_full_rel_mse"] = {"mean": float(np.mean(np_vals)), "std": float(np.std(np_vals, ddof=1)), "per_seed": np_vals}
        return out

    summary = {
        "runs": results,
        "three_seed_summary": {
            "mlp_basis__dit_hybrid": agg_seeds("mlp_dit_hybrid"),
            "trans_basis__dit_hybrid": agg_seeds("trans_dit_hybrid"),
        },
        "paired_bootstraps_s211": {
            "hybrid_alg12_vs_soft_only_noproj": paired_bootstrap(pf_map["mlp_dit_hybrid_s211"]["std_proj_full"], pf_map["mlp_dit_soft_only_s211"]["noproj_full"]),
            "hybrid_alg12_vs_soft_plus_alg2": paired_bootstrap(pf_map["mlp_dit_hybrid_s211"]["std_proj_full"], pf_map["mlp_dit_soft_only_s211"]["std_proj_full"]),
            "hybrid_alg12_vs_flow_plus_alg2": paired_bootstrap(pf_map["mlp_dit_hybrid_s211"]["std_proj_full"], pf_map["mlp_dit_flow_only_s211"]["std_proj_full"]),
            "soft_plus_alg2_vs_flow_plus_alg2": paired_bootstrap(pf_map["mlp_dit_soft_only_s211"]["std_proj_full"], pf_map["mlp_dit_flow_only_s211"]["std_proj_full"]),
        },
    }
    out_json = out_dir / "darcy_icml_suite_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== 3-SEED SUMMARY ===", flush=True)
    print(json.dumps(summary["three_seed_summary"], indent=2), flush=True)
    print("\n=== PAIRED BOOTSTRAPS (n=1000, 10k resamples) ===", flush=True)
    print(json.dumps(summary["paired_bootstraps_s211"], indent=2), flush=True)
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()

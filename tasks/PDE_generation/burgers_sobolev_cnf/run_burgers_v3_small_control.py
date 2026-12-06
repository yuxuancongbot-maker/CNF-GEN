#!/usr/bin/env python3
"""Controlled ablation isolating unified z_w space from model/step scaling on Burgers.

Matches Burgers v2 EXACTLY in model size and training steps:
  - v3_small_dit_hybrid: 4.24M params (same as v2_dit_hybrid), 25,000 steps
  - v3_small_mlp_hybrid: 5.82M params (same as v2_mlp_hybrid), 25,000 steps
ONLY changes: unified Tikhonov-tempered space z_w = (c-mean)/sqrt(std^2+tau^2) (tau=0.10) + geom=20.0.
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
    N_TRAIN,
    NSAMP,
    NT_FULL,
    NU,
    NX,
    NX_FULL,
    SEED_EVAL_OFFSET,
    TEST_START,
    project_standardized,
)

TAU = 0.10
N_TEST_EXT = 500


def run_one(name, model, lr, Phi_orth, Psi_orth, U_pca, H_pca, C_pca, b_train, energy_train, u_test, b_test, out_ckpt, steps=25000, batch=128, seed=211):
    device = "cuda"
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean = C_pca.mean(axis=0)
    std = C_pca.std(axis=0).clip(1e-6)
    w_scale = np.sqrt(std ** 2 + TAU ** 2)
    Z_w_train = ((C_pca - mean) / w_scale).astype(np.float32)

    H_w = H_pca * w_scale[None, :]
    Y_w = b_train.astype(np.float64) - (H_pca @ mean)[None, :]
    X_t = torch.tensor(Z_w_train, dtype=torch.float32, device=device)
    B_t = torch.tensor(b_train, dtype=torch.float32, device=device)
    C_t = torch.tensor(C_pca, dtype=torch.float64, device=device)
    E_t = torch.tensor(np.maximum(energy_train, 1e-30), dtype=torch.float64, device=device)
    mean32 = torch.tensor(mean, dtype=torch.float32, device=device)
    w32 = torch.tensor(w_scale, dtype=torch.float32, device=device)
    mean64_t = torch.tensor(mean, dtype=torch.float64, device=device)
    w64_t = torch.tensor(w_scale, dtype=torch.float64, device=device)
    H32 = torch.tensor(H_pca, dtype=torch.float32, device=device)
    H64_t = torch.tensor(H_pca, dtype=torch.float64, device=device)
    H_w_t = torch.tensor(H_w, dtype=torch.float64, device=device)
    Y_t = torch.tensor(Y_w, dtype=torch.float64, device=device)
    Q_w, R_w = torch.linalg.qr(H_w_t.T)

    n_params = sum(p.numel() for p in model.parameters())
    if out_ckpt.exists():
        print(f"\n=== Control Reusing {out_ckpt} ({n_params:,} params) ===", flush=True)
        model.load_state_dict(torch.load(out_ckpt, map_location="cpu", weights_only=False)["model"])
        train_s = 0.0
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=2e-5)
        gen_idx = torch.Generator(device="cpu").manual_seed(seed + 1)
        gen_dev = torch.Generator(device=device).manual_seed(seed + 2)

        print(f"\n=== Control Training {name} ({n_params:,} params, {steps} steps, tau={TAU}) ===", flush=True)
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
            clean_z = interp + (1.0 - t[:, None]) * pred
            phys = clean_z * w32 + mean32
            soft = F.mse_loss(phys @ H32.T, B_t[idx])
            z_proj, _ = project_standardized(clean_z, Y_t[idx], Q_w, R_w, H_w_t)
            c_proj = z_proj * w64_t + mean64_t
            geom = (((c_proj - C_t[idx]) ** 2).sum(dim=1) / E_t[idx]).mean()
            loss = flow + 20.0 * soft + 20.0 * geom
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 5000 == 0 or step == steps - 1:
                print(f"  [{name}] step {step:5d}  flow={flow.item():.5f}  soft={soft.item():.2e}  geom={geom.item():.2e}  {time.time()-t0:.1f}s", flush=True)

        train_s = time.time() - t0
        torch.save({"name": name, "model": model.state_dict(), "n_params": n_params, "tau": TAU}, out_ckpt)

    model.eval()
    t_ev = time.time()
    n_test = len(u_test)
    metrics = {a: {k: [] for k in ("rel_mse", "anchor_max_f32", "solve_max_fp64", "burg_script", "div_norm")} for a in ("noproj", "cnf_proj")}
    pair_a, pair_b = np.triu_indices(NSAMP, k=1)
    max_z = 0.0
    for start in range(0, n_test, 10):
        end = min(start + 10, n_test)
        fb = end - start
        b64_b = b_test[start:end]
        y_b = torch.tensor(b64_b - (H_pca @ mean)[None, :], dtype=torch.float64, device=device)
        y_rep = y_b.repeat_interleave(NSAMP, dim=0)
        b_rep = torch.tensor(b64_b, dtype=torch.float64, device=device).repeat_interleave(NSAMP, dim=0)
        cond_rep = torch.tensor(b64_b.astype(np.float32), device=device).repeat_interleave(NSAMP, dim=0)
        x0 = torch.cat([torch.randn(NSAMP, DIM, generator=torch.Generator(device=device).manual_seed(SEED_EVAL_OFFSET + idx_f), device=device) for idx_f in range(start, end)], dim=0)
        with torch.no_grad():
            x_np = x0.clone()
            x_sp = x0.clone()
            for s in range(EULER_STEPS):
                tt = torch.full((fb * NSAMP,), s / EULER_STEPS, device=device)
                x_np = x_np + model(x_np, tt, cond_rep) / EULER_STEPS
                x_sp = x_sp + model(x_sp, tt, cond_rep) / EULER_STEPS
                z_sp, _ = project_standardized(x_sp, y_rep, Q_w, R_w, H_w_t)
                x_sp = z_sp.float()
            z_sp, _ = project_standardized(x_sp, y_rep, Q_w, R_w, H_w_t)
            max_z = max(max_z, float(z_sp.abs().max().item()))
        c64_sp = z_sp * w64_t + mean64_t
        res_sp = (c64_sp @ H64_t.T - b_rep).abs().max(dim=1).values.view(fb, NSAMP).mean(dim=1).cpu().numpy()
        c_np_all = (x_np.double() * w64_t + mean64_t).cpu().numpy().reshape(fb, NSAMP, DIM)
        c_sp_all = c64_sp.cpu().numpy().reshape(fb, NSAMP, DIM)
        for loc_i in range(fb):
            p_gt = u_test[start + loc_i]
            b64 = b_test[start + loc_i]
            e_gt = float(np.mean(p_gt ** 2))
            gt_rms = float(np.sqrt(e_gt))
            for arm, c_pca_np, s_fp64 in (("noproj", c_np_all[loc_i], float("nan")), ("cnf_proj", c_sp_all[loc_i], float(res_sp[loc_i]))):
                fields = (Psi_orth[None] @ (c_pca_np @ U_pca.T).reshape(NSAMP, KT, NX)) @ Phi_orth.T
                rel_mse = float(np.mean((fields - p_gt[None]) ** 2) / e_gt)
                anc_f32 = float(np.max(np.abs(c_pca_np.astype(np.float32).astype(np.float64) @ H_pca.T - b64[None]), axis=1).mean())
                du_dx = np.gradient(fields, DX, axis=2)
                d2u = np.gradient(du_dx, DX, axis=2)
                r_scr = np.gradient(fields, DT_SCRIPT, axis=1) + fields * du_dx - NU * d2u
                div_rms = float(np.mean(np.sqrt(np.mean((c_pca_np[pair_a] - c_pca_np[pair_b]) ** 2, axis=1) * (DIM / (NT_FULL * NX_FULL)))))
                metrics[arm]["rel_mse"].append(rel_mse)
                metrics[arm]["anchor_max_f32"].append(anc_f32)
                metrics[arm]["solve_max_fp64"].append(s_fp64)
                metrics[arm]["burg_script"].append(float(np.mean(r_scr ** 2)))
                metrics[arm]["div_norm"].append(div_rms / gt_rms)

    def pack(slc):
        return {a: {k: float(np.nanmean(vals[k][slc])) for k in vals} for a, vals in metrics.items()}

    out = {"name": name, "n_params": n_params, "steps": steps, "train_s": train_s, "eval_s": time.time() - t_ev, "max_z": max_z, "test100": pack(slice(0, 100)), "test500": pack(slice(0, 500))}
    p100, p500, np100 = out["test100"]["cnf_proj"], out["test500"]["cnf_proj"], out["test100"]["noproj"]
    print(
        f"  [{name:22s}] ({n_params/1e6:.2f}M, {steps}st, max|z|={max_z:.2f}) |\n"
        f"    test100: noproj={np100['rel_mse']*100:.3f}% | cnf_proj={p100['rel_mse']*100:.3f}% (fp64={p100['solve_max_fp64']:.2e}, burg={p100['burg_script']:.2f}, div={p100['div_norm']*100:.2f}%)\n"
        f"    test500: cnf_proj={p500['rel_mse']*100:.3f}% (burg={p500['burg_script']:.2f}, div={p500['div_norm']*100:.2f}%)",
        flush=True,
    )
    return out


def main():
    out_dir = WORK_DIR / "outputs_v3_small"
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(WORK_DIR / "outputs_v2/burgers_v2_sobolev_pca.npz", allow_pickle=False) as d:
        Phi_orth = np.ascontiguousarray(d["Phi_orth"], dtype=np.float64)
        Psi_orth = np.ascontiguousarray(d["Psi_orth"], dtype=np.float64)
        U_pca = np.ascontiguousarray(d["U_pca"], dtype=np.float64)
        H_pca = np.ascontiguousarray(d["H_pca"], dtype=np.float64)
        t_idx = np.ascontiguousarray(d["t_idx"], dtype=np.int64)
        x_idx = np.ascontiguousarray(d["x_idx"], dtype=np.int64)

    C_orth = np.empty((N_TRAIN, DIM), dtype=np.float64)
    b_train = np.empty((N_TRAIN, N_COND), dtype=np.float32)
    energy_train = np.empty((N_TRAIN,), dtype=np.float64)
    with h5py.File(DATA_PATH, "r") as f:
        for s in range(0, N_TRAIN, 500):
            e = min(s + 500, N_TRAIN)
            uc = f["tensor"][s:e].astype(np.float64)
            C_orth[s:e] = ((Psi_orth.T[None] @ uc) @ Phi_orth).reshape(e - s, DIM)
            b_train[s:e] = uc[:, t_idx, :][:, :, x_idx].reshape(e - s, N_COND).astype(np.float32)
            energy_train[s:e] = np.einsum("ntx,ntx->n", uc, uc)
        u_test = f["tensor"][TEST_START : TEST_START + N_TEST_EXT].astype(np.float64)
    C_pca = np.ascontiguousarray(C_orth @ U_pca)
    b_test = u_test[:, t_idx, :][:, :, x_idx].reshape(N_TEST_EXT, N_COND)

    res = {}
    res["v3_small_dit_hybrid"] = run_one("v3_small_dit_hybrid", BurgersFlowTransformer().cuda(), 5e-4, Phi_orth, Psi_orth, U_pca, H_pca, C_pca, b_train, energy_train, u_test, b_test, out_dir / "v3_small_dit_hybrid.pt")
    res["v3_small_mlp_hybrid"] = run_one("v3_small_mlp_hybrid", BurgersFlowMLP().cuda(), 1e-3, Phi_orth, Psi_orth, U_pca, H_pca, C_pca, b_train, energy_train, u_test, b_test, out_dir / "v3_small_mlp_hybrid.pt")
    (out_dir / "burgers_v3_small_control.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out_dir / 'burgers_v3_small_control.json'}", flush=True)


if __name__ == "__main__":
    main()

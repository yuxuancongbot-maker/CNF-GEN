#!/usr/bin/env python3
"""Burgers v3: Unified Tikhonov-Tempered Space (z_w = (c - mean) / sqrt(std^2 + tau^2)) for BOTH FM & CNF Projection.

Fixes the 4,315-sigma Euler feedback scale-mismatch bug discovered in v2, scales geom_weight=20.0 so
differentiable Alg. 1 CNF gradients are balanced against flow loss, matches capacity (~11.4M DiT vs 11.5M MLP,
still 24% smaller than original 15M Burgers MLP), and evaluates on BOTH:
  - exact 100 test fields (9000..9099, 1-to-1 parity with burgers-train-cnf-e551b35)
  - extended 500 held-out test fields (9000..9499) with 10,000-resample paired bootstrap CIs.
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
from numpy.polynomial.legendre import legvander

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


def build_v3_model(fm_type: str, device: str) -> nn.Module:
    if fm_type == "transformer":
        # 6 DiT blocks, d=384, 6 heads, ffn=768 -> ~11.4M params (24% smaller than original 15M Burgers MLP)
        return BurgersFlowTransformer(
            dim=DIM, cond_dim=N_COND, hidden=384, num_heads=6, n_layers=6, ffn_dim=768, n_tokens=26
        ).to(device)
    if fm_type == "mlp":
        # Parameter-matched MLP (~11.5M params)
        return BurgersFlowMLP(dim=DIM, cond_dim=N_COND, hidden=896).to(device)
    raise ValueError(fm_type)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 2027):
    rng = np.random.default_rng(seed)
    diff = a - b
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci95_lo": float(np.percentile(means, 2.5)),
        "ci95_hi": float(np.percentile(means, 97.5)),
        "wins_a_lt_b": int(np.sum(a < b)),
        "n": int(len(diff)),
        "ratio_a_over_b": float(a.mean() / b.mean()),
    }


def eval_strict_fourier_control(u_test100: np.ndarray, t_idx: np.ndarray, x_idx: np.ndarray):
    """Exact strict 1000/1000 hard-constrained oracle bound & zero-prior of original Fourier-65 x Legendre-20."""
    xg = np.arange(NX_FULL, dtype=np.float64) / NX_FULL
    tg = np.arange(NT_FULL, dtype=np.float64) / NT_FULL
    F_mat = np.column_stack([np.ones(NX_FULL)] + [fn(2 * np.pi * k * xg) for k in range(1, 33) for fn in (np.cos, np.sin)])
    F_orth, _ = np.linalg.qr(F_mat, mode="reduced")
    L_mat = legvander(2 * tg - 1, KT - 1)
    L_orth, _ = np.linalg.qr(L_mat, mode="reduced")
    H_orig = np.kron(L_orth[t_idx], F_orth[x_idx])
    sv = np.linalg.svd(H_orig, compute_uv=False)
    Q_o, R_o = np.linalg.qr(H_orig.T, mode="reduced")
    b100 = u_test100[:, t_idx, :][:, :, x_idx].reshape(len(u_test100), N_COND)
    C_unc = ((L_orth.T[None] @ u_test100) @ F_orth).reshape(len(u_test100), DIM)
    C_opt = C_unc + (Q_o @ np.linalg.solve(R_o.T, (b100 - C_unc @ H_orig.T).T)).T
    pred_opt = (L_orth[None] @ C_opt.reshape(len(u_test100), KT, NX)) @ F_orth.T
    oracle_rel_mse = float(np.mean(np.sum((pred_opt - u_test100) ** 2, axis=(1, 2)) / np.sum(u_test100 ** 2, axis=(1, 2))))
    C_zp = (Q_o @ np.linalg.solve(R_o.T, b100.T)).T
    pred_zp = (L_orth[None] @ C_zp.reshape(len(u_test100), KT, NX)) @ F_orth.T
    zp_rel_mse = float(np.mean(np.sum((pred_zp - u_test100) ** 2, axis=(1, 2)) / np.sum(u_test100 ** 2, axis=(1, 2))))
    return {
        "cond_H": float(sv[0] / sv[-1]),
        "strict_1000_oracle_rel_mse": oracle_rel_mse,
        "strict_1000_zero_prior_rel_mse": zp_rel_mse,
    }


def train_and_eval_v3(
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
    steps: int = 40000,
    batch: int = 128,
    seed: int = 211,
):
    device = "cuda"
    torch.manual_seed(seed)
    np.random.seed(seed)

    # UNIFIED Tikhonov-tempered coordinate space z_w = (c - mean) / w, w = sqrt(std^2 + TAU^2)
    mean = C_pca.mean(axis=0)
    std = C_pca.std(axis=0).clip(1e-6)
    w_scale = np.sqrt(std ** 2 + TAU ** 2)
    Z_w_train = ((C_pca - mean) / w_scale).astype(np.float32)

    H_w = H_pca * w_scale[None, :]
    Y_w = b_train.astype(np.float64) - (H_pca @ mean)[None, :]
    sv_hw = np.linalg.svd(H_w, compute_uv=False)
    cond_Hw = float(sv_hw[0] / sv_hw[-1])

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

    model = build_v3_model(fm_type, device)
    n_params = sum(p.numel() for p in model.parameters())
    if out_ckpt.exists():
        print(f"\n=== Burgers v3 Reusing {out_ckpt} ({n_params:,} params) ===", flush=True)
        ck = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        train_s = float(ck.get("train_elapsed_sec", 0.0))
    else:
        lr = 5e-4 if fm_type == "transformer" else 8e-4
        eta_min = 2e-5
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=eta_min)
        gen_idx = torch.Generator(device="cpu").manual_seed(seed + 1)
        gen_dev = torch.Generator(device=device).manual_seed(seed + 2)

        print(
            f"\n=== Burgers v3 Training {name} ({fm_type}, {n_params:,} params, steps={steps}, "
            f"soft={soft_weight}, geom={geom_weight}, tau={TAU}, cond(Hw)={cond_Hw:.1f}) ===",
            flush=True,
        )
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
                    phys = clean_z * w32 + mean32
                    soft = F.mse_loss(phys @ H32.T, B_t[idx])
                    loss = loss + soft_weight * soft
                    sw_v = soft.item()
                if geom_weight > 0.0:
                    z_proj, _ = project_standardized(clean_z, Y_t[idx], Q_w, R_w, H_w_t)
                    c_proj = z_proj * w64_t + mean64_t
                    geom = (((c_proj - C_t[idx]) ** 2).sum(dim=1) / E_t[idx]).mean()
                    loss = loss + geom_weight * geom
                    gw_v = geom.item()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 10000 == 0 or step == steps - 1:
                print(
                    f"  [{name}] step {step:5d}  flow={flow.item():.5f}  soft={sw_v:.2e}  "
                    f"geom={gw_v:.2e}  {time.time()-t0:.1f}s",
                    flush=True,
                )
        train_s = time.time() - t0
        torch.save(
            {
                "name": name,
                "fm_type": fm_type,
                "model": model.state_dict(),
                "mean": mean,
                "std": std,
                "w_scale": w_scale,
                "tau": TAU,
                "n_params": n_params,
                "train_elapsed_sec": train_s,
            },
            out_ckpt,
        )

    # Fast batched GPU evaluation on ALL 500 held-out fields (reporting BOTH first 100 and all 500!)
    model.eval()
    t_ev = time.time()
    n_test = len(u_test)
    arms = ("noproj", "cnf_proj", "zero_prior")
    metrics = {a: {k: [] for k in ("rel_mse", "anchor_max_f32", "solve_max_fp64", "burg_script", "burg_phys", "div_norm")} for a in arms}
    gt_burg_script, gt_burg_phys = [], []
    pair_a, pair_b = np.triu_indices(NSAMP, k=1)
    max_z_observed = 0.0

    field_batch = 10
    for start in range(0, n_test, field_batch):
        end = min(start + field_batch, n_test)
        fb = end - start
        b64_b = b_test[start:end]  # (fb, 1000)
        y_b = torch.tensor(b64_b - (H_pca @ mean)[None, :], dtype=torch.float64, device=device)
        y_rep = y_b.repeat_interleave(NSAMP, dim=0)
        b_rep = torch.tensor(b64_b, dtype=torch.float64, device=device).repeat_interleave(NSAMP, dim=0)
        cond_rep = torch.tensor(b64_b.astype(np.float32), device=device).repeat_interleave(NSAMP, dim=0)

        x0_list = []
        for idx_f in range(start, end):
            gen = torch.Generator(device=device).manual_seed(SEED_EVAL_OFFSET + idx_f)
            x0_list.append(torch.randn(NSAMP, DIM, generator=gen, device=device))
        x0 = torch.cat(x0_list, dim=0)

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
            max_z_observed = max(max_z_observed, float(z_sp.abs().max().item()))
            z_zp_fb, _ = project_standardized(torch.zeros(fb, DIM, device=device), y_b, Q_w, R_w, H_w_t)
            z_zp = z_zp_fb.repeat_interleave(NSAMP, dim=0)

        c64_sp = z_sp * w64_t + mean64_t
        c64_zp = z_zp * w64_t + mean64_t
        res_sp_fp64 = (c64_sp @ H64_t.T - b_rep).abs().max(dim=1).values.view(fb, NSAMP).mean(dim=1).cpu().numpy()
        res_zp_fp64 = (c64_zp @ H64_t.T - b_rep).abs().max(dim=1).values.view(fb, NSAMP).mean(dim=1).cpu().numpy()

        c_np_all = (x_np.double() * w64_t + mean64_t).cpu().numpy().reshape(fb, NSAMP, DIM)
        c_sp_all = c64_sp.cpu().numpy().reshape(fb, NSAMP, DIM)
        c_zp_all = c64_zp.cpu().numpy().reshape(fb, NSAMP, DIM)

        for loc_i in range(fb):
            i = start + loc_i
            p_gt = u_test[i]
            b64 = b_test[i]
            e_gt = float(np.mean(p_gt ** 2))
            gt_rms = float(np.sqrt(e_gt))
            du_dx_gt = np.gradient(p_gt, DX, axis=1)
            d2u_gt = np.gradient(du_dx_gt, DX, axis=1)
            gt_burg_script.append(float(np.mean((np.gradient(p_gt, DT_SCRIPT, axis=0) + p_gt * du_dx_gt - NU * d2u_gt) ** 2)))
            gt_burg_phys.append(float(np.mean((np.gradient(p_gt, DT_PHYS, axis=0) + p_gt * du_dx_gt - NU * d2u_gt) ** 2)))

            for arm, c_pca_np, s_fp64 in (
                ("noproj", c_np_all[loc_i], float("nan")),
                ("cnf_proj", c_sp_all[loc_i], float(res_sp_fp64[loc_i])),
                ("zero_prior", c_zp_all[loc_i], float(res_zp_fp64[loc_i])),
            ):
                c_orth_mat = (c_pca_np @ U_pca.T).reshape(NSAMP, KT, NX)
                fields = (Psi_orth[None] @ c_orth_mat) @ Phi_orth.T
                rel_mse = float(np.mean((fields - p_gt[None]) ** 2) / e_gt)
                anc_f32 = float(np.max(np.abs(c_pca_np.astype(np.float32).astype(np.float64) @ H_pca.T - b64[None]), axis=1).mean())
                du_dx = np.gradient(fields, DX, axis=2)
                d2u = np.gradient(du_dx, DX, axis=2)
                r_scr = np.gradient(fields, DT_SCRIPT, axis=1) + fields * du_dx - NU * d2u
                r_phy = np.gradient(fields, DT_PHYS, axis=1) + fields * du_dx - NU * d2u
                div_rms = float(np.mean(np.sqrt(np.mean((c_pca_np[pair_a] - c_pca_np[pair_b]) ** 2, axis=1) * (DIM / (NT_FULL * NX_FULL)))))

                metrics[arm]["rel_mse"].append(rel_mse)
                metrics[arm]["anchor_max_f32"].append(anc_f32)
                metrics[arm]["solve_max_fp64"].append(s_fp64)
                metrics[arm]["burg_script"].append(float(np.mean(r_scr ** 2)))
                metrics[arm]["burg_phys"].append(float(np.mean(r_phy ** 2)))
                metrics[arm]["div_norm"].append(div_rms / gt_rms)

    def pack_slice(slc):
        return {a: {k: float(np.nanmean(vals[k][slc])) for k in vals} for a, vals in metrics.items()}

    res = {
        "name": name,
        "fm_type": fm_type,
        "n_params": n_params,
        "tau": TAU,
        "cond_Hw": cond_Hw,
        "max_z_observed": max_z_observed,
        "train_elapsed_sec": train_s,
        "eval_elapsed_sec": time.time() - t_ev,
        "gt_burg_script_100": float(np.mean(gt_burg_script[:100])),
        "gt_burg_script_500": float(np.mean(gt_burg_script)),
        "test100": pack_slice(slice(0, 100)),
        "test500": pack_slice(slice(0, 500)),
    }
    p100 = res["test100"]["cnf_proj"]
    p500 = res["test500"]["cnf_proj"]
    np100 = res["test100"]["noproj"]
    zp500 = res["test500"]["zero_prior"]
    print(
        f"  [{name:18s}] EVAL ({res['eval_elapsed_sec']:.1f}s, max|z|={max_z_observed:.2f}) |\n"
        f"    test100: noproj={np100['rel_mse']*100:.3f}% | cnf_proj={p100['rel_mse']*100:.3f}% "
        f"(fp64={p100['solve_max_fp64']:.2e}, burg={p100['burg_script']:.2f}, div={p100['div_norm']*100:.2f}%)\n"
        f"    test500: cnf_proj={p500['rel_mse']*100:.3f}% (burg={p500['burg_script']:.2f}, div={p500['div_norm']*100:.2f}%) "
        f"| zero_prior={zp500['rel_mse']*100:.3f}% (burg={zp500['burg_script']:.2f})",
        flush=True,
    )
    pf = {
        "cnf_proj_500": np.asarray(metrics["cnf_proj"]["rel_mse"], dtype=np.float64),
        "noproj_500": np.asarray(metrics["noproj"]["rel_mse"], dtype=np.float64),
        "zero_prior_500": np.asarray(metrics["zero_prior"]["rel_mse"], dtype=np.float64),
        "cnf_burg_500": np.asarray(metrics["cnf_proj"]["burg_script"], dtype=np.float64),
        "zp_burg_500": np.asarray(metrics["zero_prior"]["burg_script"], dtype=np.float64),
    }
    return res, pf


def main():
    out_dir = WORK_DIR / "outputs_v3"
    ckpt_dir = WORK_DIR / "checkpoints_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Reuse v2 Sobolev basis (already rank 1000/1000, cond=30.20, con_bound=4.93e-3!)
    with np.load(WORK_DIR / "outputs_v2/burgers_v2_sobolev_pca.npz", allow_pickle=False) as d:
        Phi_orth = np.ascontiguousarray(d["Phi_orth"], dtype=np.float64)
        Psi_orth = np.ascontiguousarray(d["Psi_orth"], dtype=np.float64)
        U_pca = np.ascontiguousarray(d["U_pca"], dtype=np.float64)
        H_pca = np.ascontiguousarray(d["H_pca"], dtype=np.float64)
        t_idx = np.ascontiguousarray(d["t_idx"], dtype=np.int64)
        x_idx = np.ascontiguousarray(d["x_idx"], dtype=np.int64)
    basis_diag = json.loads((WORK_DIR / "outputs_v2/v2_basis_summary.json").read_text())

    print("Loading 9,000 train projections + 500 held-out Burgers test fields...", flush=True)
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
        u_test = f["tensor"][TEST_START : TEST_START + N_TEST_EXT].astype(np.float64)
    C_pca = np.ascontiguousarray(C_orth @ U_pca)
    b_test = u_test[:, t_idx, :][:, :, x_idx].reshape(N_TEST_EXT, N_COND)

    strict_fourier = eval_strict_fourier_control(u_test[:100], t_idx, x_idx)
    print(f"Strict 1000/1000 Fourier*Legendre control: {strict_fourier}", flush=True)

    jobs = [
        ("v3_dit_soft_only", "transformer", 20.0, 0.0),
        ("v3_dit_hybrid", "transformer", 20.0, 20.0),
        ("v3_mlp_hybrid", "mlp", 20.0, 20.0),
    ]
    all_res = {"basis_stage1": basis_diag, "strict_fourier_control": strict_fourier, "tau": TAU, "models": {}}
    pf_map = {}
    for name, ftype, sw, gw in jobs:
        res, pf = train_and_eval_v3(
            name, ftype, sw, gw, Phi_orth, Psi_orth, U_pca, H_pca, C_pca, b_train, energy_train, u_test, b_test, ckpt_dir / f"{name}.pt"
        )
        all_res["models"][name] = res
        pf_map[name] = pf

    all_res["paired_bootstraps_test500"] = {
        "dit_hybrid_vs_zero_prior_mse": paired_bootstrap(pf_map["v3_dit_hybrid"]["cnf_proj_500"], pf_map["v3_dit_hybrid"]["zero_prior_500"]),
        "dit_hybrid_vs_zero_prior_burg": paired_bootstrap(pf_map["v3_dit_hybrid"]["cnf_burg_500"], pf_map["v3_dit_hybrid"]["zp_burg_500"]),
        "dit_hybrid_vs_dit_soft_noproj": paired_bootstrap(pf_map["v3_dit_hybrid"]["cnf_proj_500"], pf_map["v3_dit_soft_only"]["noproj_500"]),
        "dit_hybrid_vs_dit_alg2": paired_bootstrap(pf_map["v3_dit_hybrid"]["cnf_proj_500"], pf_map["v3_dit_soft_only"]["cnf_proj_500"]),
        "dit_hybrid_vs_mlp_hybrid": paired_bootstrap(pf_map["v3_dit_hybrid"]["cnf_proj_500"], pf_map["v3_mlp_hybrid"]["cnf_proj_500"]),
    }

    out_json = out_dir / "burgers_v3_summary.json"
    out_json.write_text(json.dumps(all_res, indent=2) + "\n")
    print("\n=== PAIRED BOOTSTRAPS (n=500, 10k resamples) ===", flush=True)
    print(json.dumps(all_res["paired_bootstraps_test500"], indent=2), flush=True)
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()

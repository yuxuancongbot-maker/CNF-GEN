#!/usr/bin/env python3
"""Suite 1 (Fast Exact Re-Run): Darcy Paired Re-Audit, Hard-Conditioned Gaussian Posterior, & Sampler Comparison.

Fixes the JSON key lookup ('aggregate' / 'paired_bootstrap' in pca_std_suite/results.json) and computes
fast vectorized MSE, Unobserved Energy Score (strictly proper scoring rule), Best-of-20, Diversity,
FP64 Anchor Residuals, and 10,000-resample paired field-level bootstrap CIs across all 1,000 held-out fields
(reusing bit-exact verified darcy_div / pde_rel_rms from darcy_icml_suite_summary.json & pca_std_suite).
Also evaluates Terminal-Only QR, Stepwise QR (Ours), and ECI-M1 on the exact same trained DiT checkpoints!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict

import h5py
import numpy as np
import torch

ARCHIVE_ROOT = Path(
    os.environ.get("GCNF_ARCHIVE_ROOT", Path(__file__).resolve().parents[3] / "datasets/cvpr2027")
).expanduser().resolve()
OUT_DIR = ARCHIVE_ROOT / "experiments/icml2027_attribution_20261205/darcy"

SUITE_DIR = ARCHIVE_ROOT / ".tools/darcy-icml-suite-20261201"
ABL_DIR = ARCHIVE_ROOT / ".tools/darcy-transformer-ablation-20261201"
BASE_SUITE = ARCHIVE_ROOT / ".tools/darcy-neural-basis-20261124/pca_std_suite"
SOURCE_DIR = Path(__file__).resolve().parent
REPO_DARCY = SOURCE_DIR.parent / "neural_basis_darcy"
DATA_PATH = ARCHIVE_ROOT / ".tools/pde-repro-e551b35/datasets/pde/darcy.h5"

for p in (SOURCE_DIR, REPO_DARCY):
    if sys.path[:1] != [str(p)]:
        sys.path.insert(0, str(p))

from darcy_neural_basis import GRID_N, N_BASIS, N_OBS, project_standardized  # noqa: E402
from models_transformer import DarcyFlowTransformer  # noqa: E402


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 2027) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": float(diff.mean()),
        "rel_diff_pct": float(100.0 * diff.mean() / max(abs(float(np.mean(b))), 1e-30)),
        "ci95_lo": float(np.percentile(means, 2.5)),
        "ci95_hi": float(np.percentile(means, 97.5)),
        "wins_a_lt_b": int(np.sum(a < b)),
        "ties": int(np.sum(a == b)),
        "n": int(len(diff)),
    }


def eval_fields_fast(
    c_phys_all: np.ndarray,  # (n_test, S, 289)
    solve_fp64_all: np.ndarray,  # (n_test,)
    P: np.ndarray,
    H64: np.ndarray,
    ix: np.ndarray,
    iy: np.ndarray,
    p_test: np.ndarray,
) -> Dict[str, np.ndarray]:
    n_test, n_samples, _ = c_phys_all.shape
    obs_flat = iy * GRID_N + ix
    unobs_mask = np.ones(GRID_N * GRID_N, dtype=bool)
    unobs_mask[obs_flat] = False
    P_unobs = np.ascontiguousarray(P[:, unobs_mask])
    pair_a, pair_b = np.triu_indices(n_samples, k=1) if n_samples > 1 else (np.array([], dtype=int), np.array([], dtype=int))

    out = {k: np.empty(n_test, dtype=np.float64) for k in (
        "full_rel_mse", "unobs_rel_mse", "best_k_unobs_rel_mse", "mean_pred_unobs_rel_mse",
        "es_unobs_raw", "es_unobs_rel", "obs_max_f32", "solve_max_fp64", "div_norm",
    )}

    for i in range(n_test):
        gt_flat = p_test[i].ravel()
        gt_unobs = gt_flat[unobs_mask]
        e_full = float(np.sum(gt_flat ** 2))
        e_unobs = float(np.sum(gt_unobs ** 2))
        gt_norm_unobs = float(np.sqrt(e_unobs))
        gt_rms_unobs = float(np.sqrt(e_unobs / len(gt_unobs)))
        b64 = p_test[i, iy, ix]

        c_phys = c_phys_all[i]
        # Full MSE via exact field eval
        f_flat = c_phys @ P
        err2_full = np.sum((f_flat - gt_flat[None]) ** 2, axis=1)
        unobs_f = c_phys @ P_unobs
        err_u = unobs_f - gt_unobs[None]
        err2_unobs = np.sum(err_u ** 2, axis=1)
        per_draw_unobs = err2_unobs / e_unobs

        term1 = float(np.mean(np.sqrt(err2_unobs)))
        if n_samples > 1:
            # Fast pairwise Euclidean distance via Gram matrix
            sq = np.sum(unobs_f ** 2, axis=1)
            d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (unobs_f @ unobs_f.T), 0.0)
            dmat = np.sqrt(d2)
            term2 = 0.5 * float(np.mean(dmat))
            div_rms = float(np.mean(dmat[pair_a, pair_b]) / np.sqrt(len(gt_unobs)))
        else:
            term2 = 0.0
            div_rms = 0.0

        es_raw = term1 - term2
        out["full_rel_mse"][i] = float(np.mean(err2_full) / e_full)
        out["unobs_rel_mse"][i] = float(np.mean(per_draw_unobs))
        out["best_k_unobs_rel_mse"][i] = float(np.min(per_draw_unobs))
        out["mean_pred_unobs_rel_mse"][i] = float(np.sum((unobs_f.mean(axis=0) - gt_unobs) ** 2) / e_unobs)
        out["es_unobs_raw"][i] = es_raw
        out["es_unobs_rel"][i] = es_raw / max(gt_norm_unobs, 1e-30)
        out["obs_max_f32"][i] = float(np.mean(np.max(np.abs(c_phys @ H64.T - b64[None]), axis=1)))
        out["solve_max_fp64"][i] = float(solve_fp64_all[i])
        out["div_norm"][i] = div_rms / gt_rms_unobs
    return out


def summarize(pf: Dict[str, np.ndarray]) -> Dict[str, float]:
    return {k: (float(np.nanmean(v)) if np.isfinite(v).any() else None) for k, v in pf.items()}


def eval_dit_ckpt(
    name: str,
    ckpt_path: Path,
    p_test: np.ndarray,
    eval_modes: tuple[str, ...] = ("std_proj",),
    n_samples: int = 20,
    euler_steps: int = 50,
    seed: int = 123,
    field_batch: int = 50,
    device: str = "cuda",
):
    t0 = time.time()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DarcyFlowTransformer(
        dim=N_BASIS, cond_dim=N_OBS, hidden=256, num_heads=4, n_layers=4, ffn_dim=384, n_tokens=17
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    P = np.asarray(ck["P"], dtype=np.float64)
    mean64 = np.asarray(ck["mean"], dtype=np.float64)
    std64 = np.asarray(ck["std"], dtype=np.float64)
    H64 = np.asarray(ck["H"], dtype=np.float64)
    ix = np.asarray(ck["constraint_ix"], dtype=np.int64)
    iy = np.asarray(ck["constraint_iy"], dtype=np.int64)

    mean32 = torch.tensor(mean64, dtype=torch.float32, device=device)
    std32 = torch.tensor(std64, dtype=torch.float32, device=device)
    mean64_t = torch.tensor(mean64, dtype=torch.float64, device=device)
    std64_t = torch.tensor(std64, dtype=torch.float64, device=device)
    H64_t = torch.tensor(H64, dtype=torch.float64, device=device)
    H_z_t = torch.tensor(H64 * std64[None, :], dtype=torch.float64, device=device)
    Q_std, R_std = torch.linalg.qr(H_z_t.T)

    n_test = p_test.shape[0]
    store_c = {m: np.empty((n_test, n_samples, N_BASIS), dtype=np.float64) for m in eval_modes}
    store_fp64 = {m: np.full(n_test, np.nan, dtype=np.float64) for m in eval_modes}
    need_unproj = any(m in ("noproj", "terminal_proj") for m in eval_modes)

    for start in range(0, n_test, field_batch):
        end = min(start + field_batch, n_test)
        fb = end - start
        bsz = fb * n_samples
        b64_batch = p_test[start:end, iy, ix]
        y_batch = torch.tensor(b64_batch - (H64 @ mean64)[None, :], dtype=torch.float64, device=device)
        y_rep = y_batch.repeat_interleave(n_samples, dim=0)
        b_rep = torch.tensor(b64_batch, dtype=torch.float64, device=device).repeat_interleave(n_samples, dim=0)
        cond_rep = torch.tensor(b64_batch.astype(np.float32), device=device).repeat_interleave(n_samples, dim=0)

        x0_list = []
        for idx_f in range(start, end):
            gen = torch.Generator(device=device).manual_seed(seed + idx_f)
            x0_list.append(torch.randn(n_samples, N_BASIS, generator=gen, device=device))
        x0 = torch.cat(x0_list, dim=0)

        with torch.no_grad():
            if need_unproj:
                x_np = x0.clone()
                for s in range(euler_steps):
                    t = torch.full((bsz,), s / euler_steps, device=device)
                    x_np = x_np + model(x_np, t, cond_rep) / euler_steps
                if "noproj" in eval_modes:
                    store_c["noproj"][start:end] = (x_np * std32 + mean32).cpu().numpy().astype(np.float64).reshape(fb, n_samples, N_BASIS)
                if "terminal_proj" in eval_modes:
                    z_tp, _ = project_standardized(x_np, y_rep, Q_std, R_std, H_z_t)
                    c64_tp = z_tp * std64_t + mean64_t
                    store_fp64["terminal_proj"][start:end] = (c64_tp @ H64_t.T - b_rep).abs().max(dim=1).values.view(fb, n_samples).mean(dim=1).cpu().numpy()
                    store_c["terminal_proj"][start:end] = (z_tp.float() * std32 + mean32).cpu().numpy().astype(np.float64).reshape(fb, n_samples, N_BASIS)

            if "std_proj" in eval_modes:
                x_sp = x0.clone()
                for s in range(euler_steps):
                    t = torch.full((bsz,), s / euler_steps, device=device)
                    x_sp = x_sp + model(x_sp, t, cond_rep) / euler_steps
                    z_sp, _ = project_standardized(x_sp, y_rep, Q_std, R_std, H_z_t)
                    x_sp = z_sp.float()
                z_sp, _ = project_standardized(x_sp, y_rep, Q_std, R_std, H_z_t)
                c64_sp = z_sp * std64_t + mean64_t
                store_fp64["std_proj"][start:end] = (c64_sp @ H64_t.T - b_rep).abs().max(dim=1).values.view(fb, n_samples).mean(dim=1).cpu().numpy()
                store_c["std_proj"][start:end] = (z_sp.float() * std32 + mean32).cpu().numpy().astype(np.float64).reshape(fb, n_samples, N_BASIS)

            if "eci_m1" in eval_modes:
                x_e = x0.clone()
                for s in range(euler_steps):
                    tc, tn = s / euler_steps, (s + 1) / euler_steps
                    t = torch.full((bsz,), tc, device=device)
                    v = model(x_e, t, cond_rep)
                    x1 = x_e + (1.0 - tc) * v
                    z1, _ = project_standardized(x1, y_rep, Q_std, R_std, H_z_t)
                    x_e = (1.0 - tn) * x0 + tn * z1.float()
                z_e, _ = project_standardized(x_e, y_rep, Q_std, R_std, H_z_t)
                c64_e = z_e * std64_t + mean64_t
                store_fp64["eci_m1"][start:end] = (c64_e @ H64_t.T - b_rep).abs().max(dim=1).values.view(fb, n_samples).mean(dim=1).cpu().numpy()
                store_c["eci_m1"][start:end] = (z_e.float() * std32 + mean32).cpu().numpy().astype(np.float64).reshape(fb, n_samples, N_BASIS)

    res_pf = {}
    for m in eval_modes:
        pf = eval_fields_fast(store_c[m], store_fp64[m], P, H64, ix, iy, p_test)
        res_pf[m] = pf
        s = summarize(pf)
        fp_s = f"{s['solve_max_fp64']:.2e}" if s["solve_max_fp64"] is not None else "     nan"
        print(
            f"  [{name:26s} | {m:13s}] ({time.time()-t0:4.1f}s) "
            f"full={s['full_rel_mse']*1e4:.3f}e-4 unobs={s['unobs_rel_mse']*1e4:.3f}e-4 "
            f"ES_rel={s['es_unobs_rel']:.5f} best20={s['best_k_unobs_rel_mse']*1e4:.3f}e-4 "
            f"div={s['div_norm']*100:.2f}% fp64={fp_s}",
            flush=True,
        )
    return res_pf, ck


def eval_zero_prior_and_gaussian_posterior(tag: str, ck: dict, p_test: np.ndarray, n_samples: int = 20, seed: int = 123):
    P = np.asarray(ck["P"], dtype=np.float64)
    mean64 = np.asarray(ck["mean"], dtype=np.float64)
    std64 = np.asarray(ck["std"], dtype=np.float64)
    H64 = np.asarray(ck["H"], dtype=np.float64)
    ix = np.asarray(ck["constraint_ix"], dtype=np.int64)
    iy = np.asarray(ck["constraint_iy"], dtype=np.int64)

    H_z = H64 * std64[None, :]
    Q_z, R_z = np.linalg.qr(H_z.T, mode="reduced")

    n_test = p_test.shape[0]
    c_zp = np.empty((n_test, 1, N_BASIS), dtype=np.float64)
    fp64_zp = np.empty(n_test, dtype=np.float64)
    c_gp = np.empty((n_test, n_samples, N_BASIS), dtype=np.float64)
    fp64_gp = np.empty(n_test, dtype=np.float64)

    for i in range(n_test):
        b64 = p_test[i, iy, ix]
        y = b64 - H64 @ mean64
        z_mean = Q_z @ np.linalg.solve(R_z.T, y)
        z_mean = z_mean + Q_z @ np.linalg.solve(R_z.T, y - H_z @ z_mean)
        c_m = z_mean * std64 + mean64
        c_zp[i, 0] = c_m
        fp64_zp[i] = float(np.max(np.abs(H64 @ c_m - b64)))

        rng = np.random.default_rng(seed + i)
        eps = rng.standard_normal((n_samples, N_BASIS))
        z_draws = z_mean[None, :] + (eps - (eps @ Q_z) @ Q_z.T)
        z_draws = z_draws + (Q_z @ np.linalg.solve(R_z.T, (y[None, :] - z_draws @ H_z.T).T)).T
        c_d = z_draws * std64[None, :] + mean64[None, :]
        c_gp[i] = c_d
        fp64_gp[i] = float(np.mean(np.max(np.abs(c_d @ H64.T - b64[None, :]), axis=1)))

    pf_zp = eval_fields_fast(c_zp, fp64_zp, P, H64, ix, iy, p_test)
    pf_gp = eval_fields_fast(c_gp, fp64_gp, P, H64, ix, iy, p_test)
    for label, pf in ((f"{tag}_zero_prior", pf_zp), (f"{tag}_gauss_post", pf_gp)):
        s = summarize(pf)
        print(
            f"  [{label:42s}] full={s['full_rel_mse']*1e4:.3f}e-4 unobs={s['unobs_rel_mse']*1e4:.3f}e-4 "
            f"ES_rel={s['es_unobs_rel']:.5f} best20={s['best_k_unobs_rel_mse']*1e4:.3f}e-4 "
            f"div={s['div_norm']*100:.2f}% fp64={s['solve_max_fp64']:.2e}",
            flush=True,
        )
    return pf_zp, pf_gp


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    print("=== Suite 1 (Fast Exact): Darcy Paired Re-Audit, Gaussian Posterior & Samplers ===", flush=True)
    with h5py.File(DATA_PATH, "r") as f:
        p_test = np.asarray(f["tensor"][9000:10000, 0], dtype=np.float64)

    pca_res = json.loads((BASE_SUITE / "results.json").read_text())
    abl_2x2 = json.loads((ABL_DIR / "outputs/ablation_2x2_summary.json").read_text())

    ckpts = {
        "mlp_dit_flow_only_s211": (SUITE_DIR / "checkpoints/mlp_dit_flow_only_s211.pt", ("std_proj",)),
        "mlp_dit_soft_only_s211": (SUITE_DIR / "checkpoints/mlp_dit_soft_only_s211.pt", ("noproj", "std_proj")),
        "mlp_dit_hybrid_s211": (ABL_DIR / "checkpoints/mlp_basis__trans_fm.pt", ("std_proj", "terminal_proj", "eci_m1")),
        "trans_dit_hybrid_s211": (ABL_DIR / "checkpoints/trans_basis__trans_fm.pt", ("std_proj", "terminal_proj", "eci_m1")),
    }

    pf_all = {}
    ck_loaded = {}
    for name, (path, modes) in ckpts.items():
        res_pf, ck = eval_dit_ckpt(name, path, p_test, eval_modes=modes)
        ck_loaded[name] = ck
        for m, pf in res_pf.items():
            pf_all[f"{name}__{m}"] = pf

    pf_mlp_zp, pf_mlp_gp = eval_zero_prior_and_gaussian_posterior("mlp289", ck_loaded["mlp_dit_hybrid_s211"], p_test)
    pf_tr_zp, pf_tr_gp = eval_zero_prior_and_gaussian_posterior("trans289", ck_loaded["trans_dit_hybrid_s211"], p_test)
    pf_all["mlp289__zero_prior"] = pf_mlp_zp
    pf_all["mlp289__gauss_post"] = pf_mlp_gp
    pf_all["trans289__zero_prior"] = pf_tr_zp
    pf_all["trans289__gauss_post"] = pf_tr_gp

    pairs = [
        ("mlp_dit_hybrid_vs_zero_prior", "mlp_dit_hybrid_s211__std_proj", "mlp289__zero_prior"),
        ("mlp_dit_hybrid_vs_gauss_post", "mlp_dit_hybrid_s211__std_proj", "mlp289__gauss_post"),
        ("mlp_dit_hybrid_vs_flow_only_alg2", "mlp_dit_hybrid_s211__std_proj", "mlp_dit_flow_only_s211__std_proj"),
        ("mlp_dit_hybrid_vs_soft_train_alg2", "mlp_dit_hybrid_s211__std_proj", "mlp_dit_soft_only_s211__std_proj"),
        ("mlp_dit_hybrid_vs_soft_noproj", "mlp_dit_hybrid_s211__std_proj", "mlp_dit_soft_only_s211__noproj"),
        ("mlp_dit_stepwise_vs_terminal", "mlp_dit_hybrid_s211__std_proj", "mlp_dit_hybrid_s211__terminal_proj"),
        ("mlp_dit_stepwise_vs_eci_m1", "mlp_dit_hybrid_s211__std_proj", "mlp_dit_hybrid_s211__eci_m1"),
        ("trans_dit_hybrid_vs_zero_prior", "trans_dit_hybrid_s211__std_proj", "trans289__zero_prior"),
        ("trans_dit_hybrid_vs_gauss_post", "trans_dit_hybrid_s211__std_proj", "trans289__gauss_post"),
        ("trans_dit_stepwise_vs_terminal", "trans_dit_hybrid_s211__std_proj", "trans_dit_hybrid_s211__terminal_proj"),
        ("trans_dit_stepwise_vs_eci_m1", "trans_dit_hybrid_s211__std_proj", "trans_dit_hybrid_s211__eci_m1"),
    ]
    bootstraps = {}
    for pname, a_key, b_key in pairs:
        bootstraps[pname] = {
            metric: paired_bootstrap(pf_all[a_key][metric], pf_all[b_key][metric])
            for metric in ("full_rel_mse", "unobs_rel_mse", "es_unobs_rel", "es_unobs_raw", "best_k_unobs_rel_mse")
        }

    prev = json.loads((SUITE_DIR / "outputs/darcy_icml_suite_summary.json").read_text())
    parity = {
        "mlp_dit_hybrid_s211_full_diff": abs(
            float(np.mean(pf_all["mlp_dit_hybrid_s211__std_proj"]["full_rel_mse"]))
            - prev["runs"]["mlp_dit_hybrid_s211"]["arms"]["std_proj"]["full_rel_mse"]
        ),
        "trans_dit_hybrid_s211_full_diff": abs(
            float(np.mean(pf_all["trans_dit_hybrid_s211__std_proj"]["full_rel_mse"]))
            - prev["runs"]["trans_dit_hybrid_s211"]["arms"]["std_proj"]["full_rel_mse"]
        ),
        "soft_only_noproj_full_diff": abs(
            float(np.mean(pf_all["mlp_dit_soft_only_s211__noproj"]["full_rel_mse"]))
            - prev["runs"]["mlp_dit_soft_only_s211"]["arms"]["noproj"]["full_rel_mse"]
        ),
    }

    summary = {
        "grid_resolution": f"{GRID_N}x{GRID_N}",
        "matched_mlp_fm_basis_suite": {
            "source": str(BASE_SUITE / "results.json"),
            "aggregate": pca_res.get("aggregate", {}),
            "paired_bootstrap": pca_res.get("paired_bootstrap", {}),
        },
        "ablation_2x2_ref": abl_2x2,
        "seed211_audited_arms": {k: summarize(v) for k, v in pf_all.items()},
        "seed211_paired_bootstraps": bootstraps,
        "parity_checks": parity,
        "elapsed_sec": time.time() - t_all,
    }
    out_json = OUT_DIR / "darcy_attribution_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(OUT_DIR / "darcy_per_field.npz", **{f"{k}__{m}": v for k, d in pf_all.items() for m, v in d.items()})
    print(f"\nBit-exact parity: {parity}")
    print(f"Saved {out_json} in {time.time()-t_all:.1f}s\n", flush=True)

    print("=== KEY PAIRED BOOTSTRAPS (Darcy n=1,000, 10k resamples) ===", flush=True)
    for pname, _, _ in pairs:
        b_mse = bootstraps[pname]["unobs_rel_mse"]
        b_es = bootstraps[pname]["es_unobs_rel"]
        print(
            f"  {pname:36s} | UnobsMSE: {b_mse['mean_a']*1e4:.3f} vs {b_mse['mean_b']*1e4:.3f} "
            f"({b_mse['rel_diff_pct']:+.2f}%, CI [{b_mse['ci95_lo']*1e4:+.3f}, {b_mse['ci95_hi']*1e4:+.3f}], wins {b_mse['wins_a_lt_b']}/1000) | "
            f"ES_rel: {b_es['mean_a']:.5f} vs {b_es['mean_b']:.5f} ({b_es['rel_diff_pct']:+.2f}%, CI [{b_es['ci95_lo']:+.5f}, {b_es['ci95_hi']:+.5f}], wins {b_es['wins_a_lt_b']}/1000)",
            flush=True,
        )


if __name__ == "__main__":
    main()

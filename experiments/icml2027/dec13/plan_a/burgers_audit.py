"""Experiment A1: Burgers PDE residual, spread attribution, and unbiased ES audit.

Evaluates all 3 seeds (211, 212, 213) on the exact Phase 5 H.1 test fields
(9000..9999, 20 draws/field, seed offset 872000, 50 Euler steps) with zero retraining.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import minimize_scalar
import torch

HERE = Path(__file__).resolve().parent
DEC12 = HERE.parent.parent / "dec12"
PHASE4 = DEC12 / "phase4"
PHASE5 = DEC12 / "phase5"
sys.path[:0] = [str(PHASE5), str(PHASE4)]

import evaluate as p5  # noqa: E402
import fields as f  # noqa: E402
from stats4 import paired  # noqa: E402

d = p5.d
gpu = f.gpu

SEEDS = (211, 212, 213)
S = 20
UNBIASED_FACTOR = S / (S - 1)  # 20 / 19
DT_PHYS = float(d.DT_PHYS)     # 0.01
DT_SCRIPT = float(d.DT_SCRIPT) # 1 / 201
DX = float(d.DX)               # 1 / 1024
NU = float(d.NU)               # 0.01
DIFF_COEFF = NU / math.pi

ARMS = (
    "noproj",
    "terminal_qr",
    "stepwise_qr",
    "eci_m1",
    "fm_mean",
    "rescaled_biased",
    "rescaled_unbiased",
    "scaled_gauss_biased",
    "scaled_gauss_unbiased",
    "fm_mean_gauss_biased",
    "fm_mean_gauss_unbiased",
)

COLS = (
    "mse",
    "mean_mse",
    "variance",
    "truth_dist",
    "half_pair_biased",
    "half_pair_unbiased",
    "raw_es_biased",
    "raw_es_unbiased",
    "rel_es_biased",
    "rel_es_unbiased",
    "pde_canon",
    "pde_canon_unobs",
    "pde_legacy",
    "anchor_max",
    "anchor_fail",
)

FIXED_ALPHAS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)


def fit_scale_mode(p: np.ndarray, unbiased: bool = False, hi: float = 20.0) -> dict:
    """Fit scalar spread multiplier minimizing training raw ES (biased or unbiased)."""
    a, b, c, dist = np.moveaxis(p, -1, 0)
    factor = UNBIASED_FACTOR if unbiased else 1.0
    d_mean = float(dist.mean()) * factor

    def objective(alpha: float) -> float:
        return float(
            np.sqrt(np.maximum(a + 2.0 * alpha * b + alpha * alpha * c, 0.0)).mean()
            - 0.5 * alpha * d_mean
        )

    opt = minimize_scalar(
        objective, bounds=(0.0, hi), method="bounded", options={"xatol": 1e-11}
    )
    assert opt.success
    value = min([0.0, 1.0, float(opt.x), hi], key=objective)
    return {
        "alpha": float(value),
        "train_es": objective(value),
        "es0": objective(0.0),
        "es1": objective(1.0),
    }


def load_seed_scales(seed: int) -> dict:
    """Load exact saved training quadratic matrices and compute biased & unbiased scales."""
    wdir = PHASE5 / str(seed)
    if seed == 211:
        p4_fit = np.load(PHASE4 / "burgers_fit.npy")  # (1000, 2, 20, 4)
        p5_sp = np.load(wdir / "spread_fit.npy")      # (1000, 1, 20, 4)
        q_gauss = p4_fit[:, 0]
        q_centered = p4_fit[:, 1]
        q_fm = p5_sp[:, 0]
        saved_gauss = json.loads((wdir / "scale.json").read_text())["alpha"]
        saved_fm = json.loads((wdir / "spread_scale.json").read_text())[0]["alpha"]
        saved_cent = json.loads((PHASE4 / "burgers_scales.json").read_text())[1]["alpha"]
    else:
        q_gauss = np.load(wdir / "scale_fit.npy")     # (1000, 20, 4)
        p5_sp = np.load(wdir / "spread_fit.npy")      # (1000, 2, 20, 4)
        q_fm = p5_sp[:, 0]
        q_centered = p5_sp[:, 1]
        saved_gauss = json.loads((wdir / "scale.json").read_text())["alpha"]
        sp_json = json.loads((wdir / "spread_scale.json").read_text())
        saved_fm = sp_json[0]["alpha"]
        saved_cent = sp_json[1]["alpha"]

    fit_b = {
        "fm": fit_scale_mode(q_fm, unbiased=False, hi=10.0),
        "gauss": fit_scale_mode(q_gauss, unbiased=False, hi=10.0),
        "centered": fit_scale_mode(q_centered, unbiased=False, hi=10.0),
    }
    # Assert exact reproduction of Phase 5 biased scales
    np.testing.assert_allclose(fit_b["fm"]["alpha"], saved_fm, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(fit_b["gauss"]["alpha"], saved_gauss, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(fit_b["centered"]["alpha"], saved_cent, rtol=1e-7, atol=1e-9)

    fit_u = {
        "fm": fit_scale_mode(q_fm, unbiased=True, hi=20.0),
        "gauss": fit_scale_mode(q_gauss, unbiased=True, hi=20.0),
        "centered": fit_scale_mode(q_centered, unbiased=True, hi=20.0),
    }
    return {"biased": fit_b, "unbiased": fit_u}


def burgers_pde_residuals_gpu(u_fields: torch.Tensor, unobs_int_mask: torch.Tensor):
    """Compute canonical PDEBench and legacy Burgers squared PDE residuals on GPU (FP64).

    u_fields: (B, Ns, 201, 1024) float64
    unobs_int_mask: (199, 1024) bool
    Matches run_burgers_residual_diagnosis.py exactly.
    """
    # Canonical PDEBench residual on interior t in [1..199]:
    # u_t = central difference (u[t+1] - u[t-1]) / (2 * dt) on interior, identical to np.gradient(..., dt, axis=t)[1:-1]
    u_t = (u_fields[:, :, 2:, :] - u_fields[:, :, :-2, :]) / (2.0 * DT_PHYS)
    u_int = u_fields[:, :, 1:-1, :]
    flux = 0.5 * u_int * u_int
    dflux_dx = (torch.roll(flux, -1, dims=-1) - torch.roll(flux, 1, dims=-1)) / (2.0 * DX)
    lap = (
        torch.roll(u_int, -1, dims=-1) - 2.0 * u_int + torch.roll(u_int, 1, dims=-1)
    ) / (DX * DX)
    res_can = u_t + dflux_dx - DIFF_COEFF * lap
    res_can_sq = res_can * res_can
    canon_all = res_can_sq.mean(dim=(1, 2, 3))
    canon_unobs = res_can_sq[:, :, unobs_int_mask].mean(dim=(1, 2))

    # Legacy residual on whole domain via torch.gradient (matching np.gradient)
    du_dx = torch.gradient(u_fields, spacing=DX, dim=-1)[0]
    d2u = torch.gradient(du_dx, spacing=DX, dim=-1)[0]
    du_dt = torch.gradient(u_fields, spacing=DT_SCRIPT, dim=-2)[0]
    res_leg = du_dt + u_fields * du_dx - NU * d2u
    leg_all = (res_leg * res_leg).mean(dim=(1, 2, 3))
    return canon_all, canon_unobs, leg_all


def score_batch(
    pred_flat: torch.Tensor,
    gt_flat: torch.Tensor,
    ix: np.ndarray,
    unobs_int_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute all 15 metrics for a batch of decoded fields (B, Ns, 205824) in FP64."""
    B, Ns, _ = pred_flat.shape
    err = pred_flat - gt_flat[:, None, :]
    anchor_max = err[:, :, ix].abs().amax(dim=2)  # (B, Ns)
    anchor_max_field = anchor_max.amax(dim=1)
    anchor_fail = (anchor_max > 1e-6).sum(dim=1).to(torch.float64)

    # PDE residuals on FULL decoded fields (before zeroing anchor sites!)
    u_grid = pred_flat.reshape(B, Ns, 201, 1024)
    pde_canon, pde_canon_unobs, pde_legacy = burgers_pde_residuals_gpu(
        u_grid, unobs_int_mask
    )

    # Unobserved field metrics
    err_u = err.clone()
    err_u[:, :, ix] = 0.0
    gt_u = gt_flat.clone()
    gt_u[:, ix] = 0.0
    energy = gt_u.square().sum(dim=1)
    gt_norm = energy.sqrt()

    sq = err_u.square().sum(dim=-1)  # (B, Ns)
    mse = sq.mean(dim=1) / energy
    center = err_u.mean(dim=1, keepdim=True)
    mean_mse = center.square().sum(dim=-1)[:, 0] / energy
    variance = (err_u - center).square().sum(dim=-1).mean(dim=1) / energy
    torch.testing.assert_close(mean_mse + variance, mse, rtol=1e-10, atol=1e-14)

    truth_dist = sq.sqrt().mean(dim=1)
    if Ns > 1:
        pair_b = f.pair_mean(err_u)  # (1/Ns^2) sum_{i,j} ||x_i - x_j||
        half_pair_b = 0.5 * pair_b
        half_pair_u = half_pair_b * (Ns / (Ns - 1))
    else:
        half_pair_b = torch.zeros_like(truth_dist)
        half_pair_u = torch.zeros_like(truth_dist)

    raw_es_b = truth_dist - half_pair_b
    raw_es_u = truth_dist - half_pair_u
    rel_es_b = raw_es_b / gt_norm
    rel_es_u = raw_es_u / gt_norm

    return torch.stack(
        [
            mse,
            mean_mse,
            variance,
            truth_dist,
            half_pair_b,
            half_pair_u,
            raw_es_b,
            raw_es_u,
            rel_es_b,
            rel_es_u,
            pde_canon,
            pde_canon_unobs,
            pde_legacy,
            anchor_max_field,
            anchor_fail,
        ],
        dim=1,
    )


@torch.no_grad()
def run_seed(seed: int, y_all: np.ndarray, ref: dict, ix: np.ndarray, unobs_int_mask: torch.Tensor):
    t0 = time.perf_counter()
    work = PHASE5 / str(seed)
    scales = load_seed_scales(seed)
    params = p5.checkpoint(work, seed, "mlp", "neural")
    basis = p5.basis_data(work, "neural", seed, ref)
    decode = p5.decoder(basis, ix)

    b_test = np.ascontiguousarray(y_all[:, ix])
    mu, w = map(gpu, params[1:])
    h = gpu(basis["H_pca"])
    q, r = torch.linalg.qr((h * w).T)

    # Sample the 4 schedules with exact Phase 5 H.1 seed offset 872000
    coeffs = {}
    timings = {}
    for sched in ("noproj", "terminal_qr", "stepwise_qr", "eci_m1"):
        c_arr, sec = p5.draw(params, basis, b_test, 872000, sched)
        coeffs[sched] = c_arr
        timings[sched] = float(sec)
        print(f"seed {seed} sampled {sched} in {sec:.2f}s", flush=True)

    a_b = scales["biased"]["fm"]["alpha"]
    a_u = scales["unbiased"]["fm"]["alpha"]
    beta_b = scales["biased"]["gauss"]["alpha"]
    beta_u = scales["unbiased"]["gauss"]["alpha"]
    gamma_b = scales["biased"]["centered"]["alpha"]
    gamma_u = scales["unbiased"]["centered"]["alpha"]

    sweep_alphas = list(FIXED_ALPHAS) + [a_b, a_u]

    arm_rows = {name: [] for name in ARMS}
    sweep_rows = [[] for _ in sweep_alphas]

    batch = 8
    for lo in range(0, len(y_all), batch):
        hi = min(lo + batch, len(y_all))
        gt = gpu(y_all[lo:hi])
        b_cur = gt[:, ix]
        n_cur = len(gt)

        # Decode schedules
        u_noproj = decode(gpu(coeffs["noproj"][lo:hi]))
        u_term = decode(gpu(coeffs["terminal_qr"][lo:hi]))
        u_step = decode(gpu(coeffs["stepwise_qr"][lo:hi]))
        u_eci = decode(gpu(coeffs["eci_m1"][lo:hi]))

        u_mean = u_step.mean(dim=1, keepdim=True)
        u_dev = u_step - u_mean

        # Nullspace Gaussian with exact Phase 5 seed 872000 + lo + i
        eps = p5.noise(n_cur, len(w), 872000 + lo).double()
        c0 = mu + w * (
            torch.linalg.solve_triangular(r.T, (b_cur - mu @ h.T).T, upper=False).T @ q.T
        )
        u_c0 = decode(c0[:, None])  # (B, 1, N)
        delta_c = (eps - (eps @ q) @ q.T) * w
        u_gauss = decode(delta_c)   # (B, S, N)
        u_gauss_cent = u_gauss - u_gauss.mean(dim=1, keepdim=True)

        arm_preds = {
            "noproj": u_noproj,
            "terminal_qr": u_term,
            "stepwise_qr": u_step,
            "eci_m1": u_eci,
            "fm_mean": u_mean,
            "rescaled_biased": u_mean + a_b * u_dev,
            "rescaled_unbiased": u_mean + a_u * u_dev,
            "scaled_gauss_biased": u_c0 + beta_b * u_gauss,
            "scaled_gauss_unbiased": u_c0 + beta_u * u_gauss,
            "fm_mean_gauss_biased": u_mean + gamma_b * u_gauss_cent,
            "fm_mean_gauss_unbiased": u_mean + gamma_u * u_gauss_cent,
        }
        for name in ARMS:
            arm_rows[name].append(
                score_batch(arm_preds[name], gt, ix, unobs_int_mask).cpu().numpy()
            )

        for k, aval in enumerate(sweep_alphas):
            u_sw = u_mean if aval == 0.0 else (u_mean + aval * u_dev)
            sweep_rows[k].append(
                score_batch(u_sw, gt, ix, unobs_int_mask).cpu().numpy()
            )

    arm_arr = np.stack([np.concatenate(arm_rows[name], axis=0) for name in ARMS], axis=1)
    sweep_arr = np.stack([np.concatenate(r, axis=0) for r in sweep_rows], axis=1)
    assert arm_arr.shape == (1000, len(ARMS), len(COLS)) and np.isfinite(arm_arr).all()
    assert sweep_arr.shape == (1000, len(sweep_alphas), len(COLS)) and np.isfinite(sweep_arr).all()

    # Cross-check against Phase 5 archived h1.npz and spread.npz!
    with np.load(work / "h1.npz") as old_h1:
        # old_h1 arms: ("scaled", "stepwise_qr", "terminal_qr", "eci_m1"), cols: mse, es, rel_es, truth, pair, ...
        for old_name, new_name in [
            ("scaled", "scaled_gauss_biased"),
            ("stepwise_qr", "stepwise_qr"),
            ("terminal_qr", "terminal_qr"),
            ("eci_m1", "eci_m1"),
        ]:
            oi = list(old_h1["arms"]).index(old_name)
            ni = ARMS.index(new_name)
            np.testing.assert_allclose(arm_arr[:, ni, 0], old_h1["values"][:, oi, 0], rtol=1e-6, atol=1e-10)
            np.testing.assert_allclose(arm_arr[:, ni, 6], old_h1["values"][:, oi, 1], rtol=1e-6, atol=1e-9)
    with np.load(work / "spread.npz") as old_sp:
        # old_sp arms: ["stepwise_qr", "expanded", "centered"]
        for old_name, new_name in [
            ("expanded", "rescaled_biased"),
            ("centered", "fm_mean_gauss_biased"),
        ]:
            oi = list(old_sp["arms"]).index(old_name)
            ni = ARMS.index(new_name)
            np.testing.assert_allclose(arm_arr[:, ni, 0], old_sp["values"][:, oi, 0], rtol=1e-6, atol=1e-10)
            np.testing.assert_allclose(arm_arr[:, ni, 6], old_sp["values"][:, oi, 1], rtol=1e-6, atol=1e-9)

    # Check zero anchor failures on every constrained arm
    for i, name in enumerate(ARMS):
        if name != "noproj":
            assert arm_arr[:, i, -1].sum() == 0, (seed, name, arm_arr[:, i, -2].max())

    print(
        f"seed {seed} VERIFIED vs Phase 5 in {time.perf_counter()-t0:.1f}s | "
        f"canon PDE: noproj={arm_arr[:,0,10].mean():.2f}, term={arm_arr[:,1,10].mean():.2f}, "
        f"step={arm_arr[:,2,10].mean():.2f}, rescaled={arm_arr[:,5,10].mean():.2f}, "
        f"gauss={arm_arr[:,7,10].mean():.2f}",
        flush=True,
    )
    return arm_arr, sweep_arr, scales, timings


@torch.no_grad()
def main():
    print("GPU:", torch.cuda.get_device_name(), flush=True)
    ref = d.load_basis_v3()
    ix = (ref["t_idx"][:, None] * 1024 + ref["x_idx"]).ravel()
    off_mask = np.ones((201, 1024), dtype=bool)
    off_mask[np.ix_(ref["t_idx"], ref["x_idx"])] = False
    unobs_int_mask = torch.as_tensor(off_mask[1:-1], device="cuda")

    with h5py.File(d.DATA_PATH, "r") as src:
        y_all = src["tensor"][9000:10000].reshape(1000, -1).astype(np.float64)

    # Ground truth PDE residual on the 1,000 test fields
    gt_can, gt_can_u, gt_leg = [], [], []
    for lo in range(0, 1000, 32):
        g = gpu(y_all[lo : lo + 32]).reshape(-1, 1, 201, 1024)
        c1, c2, c3 = burgers_pde_residuals_gpu(g, unobs_int_mask)
        gt_can.append(c1.cpu().numpy())
        gt_can_u.append(c2.cpu().numpy())
        gt_leg.append(c3.cpu().numpy())
    gt_pde = {
        "pde_canon": float(np.concatenate(gt_can).mean()),
        "pde_canon_unobs": float(np.concatenate(gt_can_u).mean()),
        "pde_legacy": float(np.concatenate(gt_leg).mean()),
    }
    print("GT PDE residuals (1000 fields):", gt_pde, flush=True)

    all_arms = []
    all_sweeps = []
    all_scales = {}
    all_timings = {}
    for seed in SEEDS:
        a, sw, sc, tm = run_seed(seed, y_all, ref, ix, unobs_int_mask)
        all_arms.append(a)
        all_sweeps.append(sw)
        all_scales[str(seed)] = sc
        all_timings[str(seed)] = tm

    arms_arr = np.stack(all_arms, axis=0)    # (3, 1000, n_arms, n_cols)
    sweeps_arr = np.stack(all_sweeps, axis=0)  # (3, 1000, n_alpha, n_cols)

    np.savez(
        HERE / "burgers_audit.npz",
        seeds=np.array(SEEDS),
        fields=np.arange(9000, 10000),
        arms=np.array(ARMS),
        columns=np.array(COLS),
        arm_values=arms_arr,
        sweep_values=sweeps_arr,
        fixed_alphas=np.array(FIXED_ALPHAS),
    )

    # Pooled summary (average across 3 seeds per field, then paired bootstrap over 1,000 fields)
    pooled_arms = arms_arr.mean(axis=0)  # (1000, n_arms, n_cols)
    summary_arms = {}
    for i, name in enumerate(ARMS):
        per_seed = {
            str(SEEDS[s]): {
                COLS[c]: float(arms_arr[s, :, i, c].mean())
                for c in range(len(COLS) - 2)
            }
            for s in range(len(SEEDS))
        }
        entry = {
            COLS[c]: float(pooled_arms[:, i, c].mean()) for c in range(len(COLS) - 2)
        }
        entry["worst_anchor"] = float(arms_arr[:, :, i, -2].max())
        entry["total_anchor_failures"] = int(arms_arr[:, :, i, -1].sum())
        entry["per_seed"] = per_seed
        summary_arms[name] = entry

    # Key paired contrasts (3-seed pooled per field, 10,000 resamples, seed 2027)
    def contrast(a_name: str, b_name: str, col_names: tuple[str, ...]):
        ia, ib = ARMS.index(a_name), ARMS.index(b_name)
        return {
            c: paired(pooled_arms[:, ia, COLS.index(c)] - pooled_arms[:, ib, COLS.index(c)])
            for c in col_names
        }

    key_cols = ("mse", "half_pair_biased", "half_pair_unbiased", "raw_es_biased", "raw_es_unbiased", "rel_es_unbiased", "pde_canon", "pde_legacy")
    contrasts = {
        "terminal_minus_noproj": contrast("terminal_qr", "noproj", key_cols),
        "stepwise_minus_terminal": contrast("stepwise_qr", "terminal_qr", key_cols),
        "stepwise_minus_noproj": contrast("stepwise_qr", "noproj", key_cols),
        "rescaled_b_minus_stepwise": contrast("rescaled_biased", "stepwise_qr", key_cols),
        "rescaled_u_minus_stepwise": contrast("rescaled_unbiased", "stepwise_qr", key_cols),
        "rescaled_u_minus_scaled_gauss_u": contrast("rescaled_unbiased", "scaled_gauss_unbiased", key_cols),
        "rescaled_u_minus_fm_mean_gauss_u": contrast("rescaled_unbiased", "fm_mean_gauss_unbiased", key_cols),
        "stepwise_minus_scaled_gauss_u": contrast("stepwise_qr", "scaled_gauss_unbiased", key_cols),
        "eci_minus_scaled_gauss_u": contrast("eci_m1", "scaled_gauss_unbiased", key_cols),
        "rescaled_b_minus_fm_mean_gauss_b": contrast("rescaled_biased", "fm_mean_gauss_biased", key_cols),
    }

    sweep_labels = [f"{a:.1f}" for a in FIXED_ALPHAS] + ["alpha_biased", "alpha_unbiased"]
    pooled_sweep = sweeps_arr.mean(axis=0)
    sweep_summary = []
    for k, lbl in enumerate(sweep_labels):
        sweep_summary.append(
            {
                "label": lbl,
                **{COLS[c]: float(pooled_sweep[:, k, c].mean()) for c in range(len(COLS) - 2)},
                "worst_anchor": float(sweeps_arr[:, :, k, -2].max()),
            }
        )

    out = {
        "gt_pde": gt_pde,
        "scales": all_scales,
        "timings": all_timings,
        "arms": summary_arms,
        "contrasts": contrasts,
        "alpha_sweep": sweep_summary,
    }
    (HERE / "burgers_audit.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    print("Saved burgers_audit.json and burgers_audit.npz successfully!", flush=True)


if __name__ == "__main__":
    main()

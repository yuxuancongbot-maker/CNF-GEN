#!/usr/bin/env python3
"""PCFM-FK sampler (raw stage only).

Implements Physics-Constrained Flow Matching (PCFM, Algorithm 1) adapted to
DROID 4-anchor EE FK constraints on normalized B-spline coefficients.

Official algorithm:
  Utkarsh et al., "Physics-Constrained Flow Matching: Sampling Generative
  Models with Hard Constraints", arXiv:2506.04171v2, Algorithm 1.
  https://arxiv.org/html/2506.04171v2

This script produces the raw PCFM sample (before the final bounded Euclidean
FK solve, which is handled by another worker).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import load_dit_from_checkpoint
from train import ANCHORS, controls_from_beta, pose_condition, trajectory

DEFAULT_CHECKPOINT = "/home/gcp-vm-new/workspace/cvpr2027/experiments/motion_field_fk_cnf_20261203/checkpoints/base_seed211.pt"
ALGORITHM_URL = "https://arxiv.org/html/2506.04171v2"


def load_data(split: str):
    with np.load(ROOT / "data" / "pose_dataset_eval.npz") as ds:
        q = ds[f"q_{split}"]
        p = ds[f"p_{split}"][:, list(ANCHORS)]
        R = ds[f"R_{split}"][:, list(ANCHORS)]
        episode = ds[f"episode_{split}"]
        start = ds[f"start_{split}"]
    return q, p, R, episode, start


def make_condition(q0, p, R, stats, device):
    q0t = torch.as_tensor(q0, dtype=torch.float64, device=device)
    pt = torch.as_tensor(p, dtype=torch.float64, device=device)
    Rt = torch.as_tensor(R, dtype=torch.float64, device=device)
    return pose_condition(q0t, pt, Rt, stats)


# ---------------------------------------------------------------------------
# FK constraint residual: beta (B,23,7) -> (B,24) pose residual at 4 anchors
# ---------------------------------------------------------------------------

def anchor_pose_residual(beta: torch.Tensor, q0: torch.Tensor,
                         target_p: torch.Tensor, target_R: torch.Tensor,
                         basis: torch.Tensor, coef_mean: torch.Tensor,
                         coef_std: torch.Tensor) -> torch.Tensor:
    """24-dim residual [pos_err(3), rot_log(3)] per anchor, stacked -> (B,24)."""
    import kinematics

    controls = controls_from_beta(beta, q0, coef_mean, coef_std)  # (B,24,7)
    anchor_basis = basis[list(ANCHORS)].to(beta.dtype).to(beta.device)  # (4,24)
    qa = torch.einsum("tk,bkj->btj", anchor_basis, controls)  # (B,4,7)
    B = qa.shape[0]
    nodes = qa.reshape(-1, 7)
    tp = target_p.reshape(-1, 3)
    tr = target_R.reshape(-1, 3, 3)

    def res_one(qi, pi, Ri):
        p, R, _ = kinematics.fk(qi)
        return kinematics.pose_residual(p, R, pi, Ri)

    r = torch.vmap(res_one)(nodes, tp, tr)  # (B*4,6)
    return r.reshape(B, 24)


def _single_anchor_residual(beta_b, q0_b, tp_a, tr_a, anchor_row,
                            coef_mean, coef_std):
    """Residual for one anchor: (6,). beta_b (23,7), anchor_row (24,)."""
    import kinematics

    controls = controls_from_beta(beta_b.unsqueeze(0), q0_b.unsqueeze(0),
                                  coef_mean, coef_std)[0]  # (24,7)
    qa = torch.einsum("k,kj->j", anchor_row.to(beta_b.dtype), controls)  # (7,)
    p, R, _ = kinematics.fk(qa.unsqueeze(0))
    return kinematics.pose_residual(p[0], R[0], tp_a, tr_a)  # (6,)


def batched_per_anchor_jacobian(beta: torch.Tensor, q0: torch.Tensor,
                                target_p: torch.Tensor, target_R: torch.Tensor,
                                basis: torch.Tensor, coef_mean: torch.Tensor,
                                coef_std: torch.Tensor) -> torch.Tensor:
    """Jacobian dh/dbeta, shape (B,24,23,7), as batched per-anchor Jacobians.

    For each of the 4 anchors we compute jacrev of the 6-dim pose residual
    w.r.t. beta (23,7), vmapped over batch. Stack anchors -> (B,24,23,7).
    """
    B = beta.shape[0]
    anchor_rows = basis[list(ANCHORS)].to(beta.dtype).to(beta.device)  # (4,24)
    J_blocks = []
    for a_idx in range(len(ANCHORS)):
        ar = anchor_rows[a_idx]
        tp_a = target_p[:, a_idx]  # (B,3)
        tr_a = target_R[:, a_idx]  # (B,3,3)

        def res_fn(bb, q0b, tpb, trb, _ar=ar):
            return _single_anchor_residual(bb, q0b, tpb, trb, _ar, coef_mean, coef_std)

        jac_fn = torch.func.jacrev(res_fn, argnums=0)  # (6,23,7)
        J_a = torch.vmap(jac_fn)(beta, q0, tp_a, tr_a)  # (B,6,23,7)
        J_blocks.append(J_a)
    J = torch.cat(J_blocks, dim=1)  # (B,24,23,7)
    return J


def least_norm_gn_projection(beta: torch.Tensor, q0: torch.Tensor,
                             target_p: torch.Tensor, target_R: torch.Tensor,
                             basis: torch.Tensor, coef_mean: torch.Tensor,
                             coef_std: torch.Tensor,
                             damping: float = 1e-6,
                             max_iter: int = 1) -> tuple[torch.Tensor, dict]:
    """Least-norm Gauss-Newton projection: beta <- beta - J^T (J J^T + d I)^-1 h.

    Batched per-anchor Jacobians, Euclidean least-norm in beta space.
    Returns (beta_proj, info).
    """
    b = beta
    info = {"gn_iters": 0, "gn_residual_pre": None, "gn_residual_post": None}
    for it in range(max_iter):
        r = anchor_pose_residual(b, q0, target_p, target_R, basis, coef_mean, coef_std)  # (B,24)
        if it == 0:
            info["gn_residual_pre"] = float(r.detach().abs().amax(dim=1).mean().cpu())
        J = batched_per_anchor_jacobian(b, q0, target_p, target_R, basis, coef_mean, coef_std)
        Bsz = b.shape[0]
        Jf = J.reshape(Bsz, 24, -1)  # (B,24,161)
        JJt = torch.bmm(Jf, Jf.transpose(1, 2))  # (B,24,24)
        eye = torch.eye(24, device=b.device, dtype=b.dtype).unsqueeze(0)
        # adaptive damping by scale
        diag_mean = JJt.diagonal(dim1=-2, dim2=-1).abs().mean(dim=1, keepdim=True).clamp_min(1.0)
        reg = damping * diag_mean[:, :, None]
        system = JJt + reg * eye
        rhs = r.unsqueeze(-1)  # (B,24,1)
        try:
            lam = torch.linalg.solve(system, rhs)
        except torch.linalg.LinAlgError:
            lam = torch.linalg.lstsq(system, rhs).solution
        delta = torch.bmm(Jf.transpose(1, 2), lam).squeeze(-1)  # (B,161)
        b = b - delta.reshape(Bsz, 23, 7)
        info["gn_iters"] = it + 1
    r_post = anchor_pose_residual(b, q0, target_p, target_R, basis, coef_mean, coef_std)
    info["gn_residual_post"] = float(r_post.detach().abs().amax(dim=1).mean().cpu())
    info["gn_residual_post_max"] = float(r_post.detach().abs().amax().cpu())
    return b, info


def relaxed_penalty_correction(u_hat: torch.Tensor, u0_noise: torch.Tensor,
                               tau_prime: float, v_theta_fn,
                               q0: torch.Tensor, target_p: torch.Tensor,
                               target_R: torch.Tensor, basis: torch.Tensor,
                               coef_mean: torch.Tensor, coef_std: torch.Tensor,
                               lam: float = 1.0, steps: int = 4,
                               lr: float = 0.05) -> tuple[torch.Tensor, int]:
    """Relaxed constraint correction (PCFM Alg.1 line 10).

    argmin_u ||u - u_hat||^2 + lam * ||h(u + gamma * v_theta(u, tau'))||^2
    with gamma = 1 - tau'. Returns (u_corr, nfe_extra).
    """
    gamma = 1.0 - float(tau_prime)
    u = u_hat.detach().clone()
    nfe = 0
    for _ in range(steps):
        u_var = u.detach().requires_grad_(True)
        v = v_theta_fn(u_var, tau_prime)
        nfe += 1
        u_end = u_var + gamma * v
        h = anchor_pose_residual(u_end, q0, target_p, target_R, basis, coef_mean, coef_std)
        loss = ((u_var - u_hat) ** 2).mean() + lam * (h ** 2).mean()
        if not torch.isfinite(loss):
            break
        grad = torch.autograd.grad(loss, u_var)[0]
        if not torch.isfinite(grad).all():
            break
        u = (u_var - lr * grad).detach()
    return u, nfe


# ---------------------------------------------------------------------------
# PCFM sampling
# ---------------------------------------------------------------------------

def pcfm_sample(net, noise: torch.Tensor, cond: torch.Tensor,
                q0: torch.Tensor, target_p: torch.Tensor, target_R: torch.Tensor,
                basis: torch.Tensor, coef_mean: torch.Tensor, coef_std: torch.Tensor,
                macrosteps: int = 50, gn_damping: float = 1e-6,
                correction_lam: float = 1.0, correction_steps: int = 4,
                correction_lr: float = 0.05) -> tuple[torch.Tensor, dict]:
    """PCFM Algorithm 1 adapted to beta-space FK constraints.

    Returns (beta_final, stats).
    """
    device = noise.device
    dtype = torch.float64
    # Work in float64 for constraint/Jacobian stability; model eval in float32.
    u = noise.detach().to(device=device, dtype=torch.float32)  # current state
    u0_noise = u.clone()  # same initial noise for OT reverse (Alg.1 line 9)
    cond_f = cond.detach().to(device=device, dtype=torch.float32)

    nfe = 0
    jac_calls = 0
    gn_calls = 0
    projection_residuals = []
    step_times = []

    def v_theta_fn(u_in, tau_scalar):
        # u_in: (B,23,7) float32 or float64
        tau_t = torch.full((u_in.shape[0],), float(tau_scalar), device=device, dtype=torch.float32)
        with torch.no_grad():
            v = net(u_in.float(), tau_t, cond_f)
        return v.to(dtype)

    def v_theta_fn_grad(u_in, tau_scalar):
        # allows grad through u_in for relaxed correction
        tau_t = torch.full((u_in.shape[0],), float(tau_scalar), device=device, dtype=torch.float32)
        v = net(u_in.float(), tau_t, cond_f)
        return v.to(dtype)

    Bsz = u.shape[0]
    q0d = q0.to(device=device, dtype=dtype)
    tpd = target_p.to(device=device, dtype=dtype)
    trd = target_R.to(device=device, dtype=dtype)
    basisd = basis.to(device=device, dtype=dtype)
    cmd = coef_mean.to(device=device, dtype=dtype)
    csd = coef_std.to(device=device, dtype=dtype)

    for k in range(macrosteps):
        t0 = time.time()
        tau = k / macrosteps
        tau_prime = (k + 1) / macrosteps

        # Line 6: one Euler shooting to clean endpoint
        u_d = u.to(dtype)
        with torch.no_grad():
            v_tau = v_theta_fn(u_d, tau)
        nfe += 1
        u1 = u_d + (1.0 - tau) * v_tau  # (B,23,7)

        # Line 7-8: batched per-anchor Jacobians + least-norm GN projection
        u_proj, gn_info = least_norm_gn_projection(
            u1, q0d, tpd, trd, basisd, cmd, csd,
            damping=gn_damping, max_iter=1,
        )
        gn_calls += 1
        jac_calls += gn_info.get("gn_iters", 1) * Bsz  # per-sample Jacobian evals
        projection_residuals.append({
            "step": k,
            "tau": tau,
            "pre_mean_max_abs": gn_info["gn_residual_pre"],
            "post_mean_max_abs": gn_info["gn_residual_post"],
            "post_max_abs": gn_info["gn_residual_post_max"],
        })

        # Line 9: OT reverse with same initial noise
        u0_d = u0_noise.to(dtype)
        u_hat_tau_prime = u0_d + tau_prime * (u_proj - u0_d)

        # Line 10: relaxed penalty correction
        u_corr, nfe_corr = relaxed_penalty_correction(
            u_hat_tau_prime, u0_d, tau_prime, v_theta_fn_grad,
            q0d, tpd, trd, basisd, cmd, csd,
            lam=correction_lam, steps=correction_steps, lr=correction_lr,
        )
        nfe += nfe_corr

        u = u_corr.to(torch.float32)
        step_times.append(time.time() - t0)

    # Final state (raw PCFM output; no final bounded Euclidean FK solve here -
    # that is handled by another worker per task spec).
    beta_final = u.to(dtype)
    with torch.no_grad():
        r_final = anchor_pose_residual(beta_final, q0d, tpd, trd, basisd, cmd, csd)

    stats = {
        "macrosteps": macrosteps,
        "actual_nfe": int(nfe),
        "shooting_nfe": int(macrosteps),
        "correction_nfe": int(nfe - macrosteps),
        "gn_projection_calls": int(gn_calls),
        "jacobian_batch_evals": int(jac_calls),
        "final_residual_mean_max_abs": float(r_final.abs().amax(dim=1).mean().cpu()),
        "final_residual_max_abs": float(r_final.abs().amax().cpu()),
        "projection_residuals": projection_residuals,
        "mean_step_seconds": float(np.mean(step_times)) if step_times else 0.0,
        "total_step_seconds": float(np.sum(step_times)),
    }
    return beta_final, stats


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    ck_path = Path(args.checkpoint)
    ck = torch.load(ck_path, map_location=device, weights_only=False)
    net = load_dit_from_checkpoint(ck, device)
    stats_ck = ck["cond_stats"]
    stats_ck = {k: torch.as_tensor(v, dtype=torch.float64, device=device) for k, v in stats_ck.items()}
    basis = torch.as_tensor(ck["basis"], dtype=torch.float64, device=device)
    cm = torch.as_tensor(ck["coef_mean"], dtype=torch.float64, device=device)
    cs = torch.as_tensor(ck["coef_std"], dtype=torch.float64, device=device)

    q, p, R, episode, start = load_data(args.split)
    n, draws = len(q), args.draws
    cond = make_condition(q[:, 0], p, R, stats_ck, device)
    cond = cond.repeat_interleave(draws, dim=0)

    g = torch.Generator(device=device).manual_seed(args.seed)
    noise = torch.randn((n * draws, 23, 7), generator=g, device=device, dtype=torch.float32)

    q0 = torch.as_tensor(q[:, 0], dtype=torch.float64, device=device).repeat_interleave(draws, dim=0)
    target_p = torch.as_tensor(p, dtype=torch.float64, device=device).repeat_interleave(draws, dim=0)
    target_R = torch.as_tensor(R, dtype=torch.float64, device=device).repeat_interleave(draws, dim=0)

    started = time.time()
    all_beta = []
    all_stats = []
    batch = args.batch
    total = n * draws
    for lo in range(0, total, batch):
        hi = min(lo + batch, total)
        print(json.dumps({"event": "batch_start", "lo": lo, "hi": hi, "total": total}), flush=True)
        beta_b, st_b = pcfm_sample(
            net,
            noise=noise[lo:hi],
            cond=cond[lo:hi],
            q0=q0[lo:hi],
            target_p=target_p[lo:hi],
            target_R=target_R[lo:hi],
            basis=basis, coef_mean=cm, coef_std=cs,
            macrosteps=args.macrosteps,
            gn_damping=args.gn_damping,
            correction_lam=args.correction_lam,
            correction_steps=args.correction_steps,
            correction_lr=args.correction_lr,
        )
        all_beta.append(beta_b.detach().cpu())
        all_stats.append(st_b)
        print(json.dumps({"event": "batch_done", "lo": lo, "hi": hi, "nfe": st_b["actual_nfe"],
                          "final_residual_mean_max_abs": st_b["final_residual_mean_max_abs"]}), flush=True)

    beta = torch.cat(all_beta, dim=0)
    wall_seconds = time.time() - started

    # Decode to q/controls
    controls = controls_from_beta(beta.to(device), q0, cm, cs)
    qhat = trajectory(controls, basis)
    q_arr = qhat.cpu().numpy().reshape(n, draws, 65, 7)
    controls_arr = controls.cpu().numpy().reshape(n, draws, 24, 7)

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        q=q_arr,
        controls=controls_arr,
        episode_id=episode,
        start_frame=start,
        draw_id=np.arange(draws),
        method=np.array("raw_pcfm_fk"),
        seed=np.array(args.seed),
        basis_kind=np.array("clamped_bspline24"),
        beta_raw=beta.cpu().numpy(),
    )

    # Aggregate stats
    total_nfe = int(sum(s["actual_nfe"] for s in all_stats))
    total_shooting = int(sum(s["shooting_nfe"] for s in all_stats))
    total_correction = int(sum(s["correction_nfe"] for s in all_stats))
    total_gn = int(sum(s["gn_projection_calls"] for s in all_stats))
    total_jac = int(sum(s["jacobian_batch_evals"] for s in all_stats))
    # For comparison: standard FM sampling with 50 Euler steps = 50 NFE per sample batch pass,
    # but NFE counted per model forward call; here 3310 samples batched together count as 1 call per step in our accounting?
    # We report actual model forward calls (NFE) as number of v_theta evaluations *not* multiplied ambiguously;
    # v_theta_fn uses no_grad and runs on batch; we count 1 NFE per macrostep shooting + correction_steps per macrostep = 1+4=5 per macrostep, 250 per sample-trajectory over 50 macrosteps.
    nfe_per_sample_trajectory = args.macrosteps * (1 + args.correction_steps)
    baseline_fm_nfe_per_sample_trajectory = args.macrosteps  # 50-step Euler FM baseline

    meta = {
        "method": "raw_pcfm_fk",
        "seed": args.seed,
        "checkpoint": str(ck_path),
        "checkpoint_sha256": hashlib.sha256(ck_path.read_bytes()).hexdigest(),
        "prediction_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "split": args.split,
        "draws": draws,
        "macrosteps": args.macrosteps,
        "noise_seed": args.seed,
        "noise_pairing": "shared (clip,draw) master noise across all methods for a seed; torch.randn((N*draws,23,7), generator=manual_seed(seed))",
        "sampling_seconds": wall_seconds,
        "nfe": {
            "total_model_forward_calls": total_nfe,
            "shooting_model_calls": total_shooting,
            "correction_model_calls": total_correction,
            "per_sample_trajectory_model_calls": nfe_per_sample_trajectory,
            "baseline_fm_euler50_per_sample_trajectory": baseline_fm_nfe_per_sample_trajectory,
            "nfe_ratio_vs_fm50": nfe_per_sample_trajectory / baseline_fm_nfe_per_sample_trajectory,
        },
        "call_budget": {
            "gn_projection_calls": total_gn,
            "jacobian_batch_evals_total": total_jac,
            "jacobian_evals_per_macrostep_per_batch": "1 GN iter * 4 per-anchor Jacobians (vmapped over batch)",
            "note": "Model NFE counts v_theta forward evaluations; Jacobian/FK evaluations are reported separately as constraint calls.",
        },
        "pcfm": {
            "algorithm": "PCFM Algorithm 1",
            "paper": "Physics-Constrained Flow Matching: Sampling Generative Models with Hard Constraints",
            "url": ALGORITHM_URL,
            "adaptations": [
                "Applied to normalized B-spline coefficient space beta in R^(23x7) for DROID-conditioned motion generation, not PDE fields.",
                "Constraint h(beta)=0 enforces 4-anchor EE pose residuals (position+SO3 log, 24 dims total) via batched per-anchor Jacobians through FK.",
                "Line 6 shooting uses one Euler step from tau to 1: u1 = u + (1-tau)*v_theta(u,tau), as requested (clean endpoint estimate).",
                "Line 7-8 uses least-norm Gauss-Newton projection in Euclidean beta space: delta = -J^T (J J^T + damp I)^-1 h, with 1 GN iteration per macrostep.",
                "Line 9 OT reverse uses same initial noise u0: u_hat_{tau'} = u0 + tau'*(u_proj-u0), exact OT interpolant.",
                "Line 10 relaxed penalty correction minimizes ||u-u_hat||^2 + lam*||h(u + (1-tau')*v_theta(u,tau'))||^2 with gradient descent; model gradients enabled only in correction.",
                "No final bounded Euclidean FK solve in this raw stage; terminal hard/bounded solve is delegated to another worker.",
                "No final strong smoothing in baseline raw output.",
                "FK/Jacobians evaluated in float64 for numerical stability; model forward in float32.",
            ],
            "gn_damping": args.gn_damping,
            "correction_lam": args.correction_lam,
            "correction_steps": args.correction_steps,
            "correction_lr": args.correction_lr,
        },
        "final_residual_mean_max_abs": float(np.mean([s["final_residual_mean_max_abs"] for s in all_stats])),
        "final_residual_max_abs": float(np.max([s["final_residual_max_abs"] for s in all_stats])),
        "raw_preprojection_arm": False,
        "raw_stage": "pcfm_raw_before_bounded_euclidean_fk_solve",
        "controls_are_physical_radians": True,
        "batch_stats": [
            {
                "actual_nfe": s["actual_nfe"],
                "final_residual_mean_max_abs": s["final_residual_mean_max_abs"],
                "final_residual_max_abs": s["final_residual_max_abs"],
                "mean_step_seconds": s["mean_step_seconds"],
            }
            for s in all_stats
        ],
    }
    meta_path = out.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    summary = {
        "output": str(out),
        "meta": str(meta_path),
        "wall_seconds": wall_seconds,
        "nfe_per_trajectory": nfe_per_sample_trajectory,
        "final_residual_mean_max_abs": meta["final_residual_mean_max_abs"],
        "final_residual_max_abs": meta["final_residual_max_abs"],
    }
    print(json.dumps({"event": "done", **summary}), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Raw PCFM-FK sampler")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--seed", type=int, default=211)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--macrosteps", type=int, default=50)
    ap.add_argument("--gn-damping", type=float, default=1e-6)
    ap.add_argument("--correction-lam", type=float, default=1.0)
    ap.add_argument("--correction-steps", type=int, default=4)
    ap.add_argument("--correction-lr", type=float, default=0.05)
    ap.add_argument("--output", default="predictions/raw_pcfm_seed211.npz")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()

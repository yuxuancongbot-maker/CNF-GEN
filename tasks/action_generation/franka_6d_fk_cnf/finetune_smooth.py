#!/usr/bin/env python3
"""IFT H2-smooth fine-tuning: two arms from same base_seed211.

Arms:
  - pre: raw auxiliary geometry loss on predicted xhat at high t>=0.85 (no projection).
  - ift: auxiliary geometry loss after differentiable (KKT IFT) projection at high t>=0.85.

Both use matched FM velocity loss + frozen prior distillation, non-anchor joint MSE
on 60 frames (anchors excluded), and the exact same paired sample plan (seeded RNG).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from model import DiT, load_dit_from_checkpoint

ROOT = Path(__file__).resolve().parent
PYTHON = "/home/gcp-vm-new/workspace/cvpr2027/.tools/hardflow-d3il-20261201/.venv/bin/python"
BASE_CKPT = ROOT / "checkpoints/base_seed211.pt"
GATE_PATH = ROOT / "results/smooth_gate.json"

ANCHORS = (16, 32, 48, 64)
ANCHOR_SET_ALL = (0, 16, 32, 48, 64)
UNKNOWN_FRAMES = tuple(i for i in range(65) if i not in ANCHOR_SET_ALL)
N_FREE = 23

# Defaults per user request
UPDATES = 1000
BATCH = 16
SEED = 211
HIGH_T = 0.85
AUX_WEIGHT = 1.0
DISTILL_WEIGHT = 1.0
LR = 1e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
SAMPLE_STEPS = 50
SAMPLE_DRAWS = 10


def log(msg, path=None):
    line = json.dumps(msg, sort_keys=True, default=str)
    print(line, flush=True)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def bspline_basis(device):
    s = torch.arange(65, dtype=torch.float64, device=device)[:, None] / 64.0
    knots = torch.cat(
        (
            torch.zeros(4, dtype=torch.float64, device=device),
            torch.arange(1, 21, dtype=torch.float64, device=device) / 21.0,
            torch.ones(4, dtype=torch.float64, device=device),
        )
    )
    x = torch.where(s == 1, s - 1e-14, s)
    y = ((x >= knots[:-1]) & (x < knots[1:])).to(torch.float64)
    for p in range(1, 4):
        n = len(knots) - 1 - p
        d1 = knots[p : p + n] - knots[:n]
        d2 = knots[p + 1 : p + 1 + n] - knots[1 : 1 + n]
        l = torch.where(d1 != 0, (x - knots[:n]) / d1.clamp_min(1e-30), 0)
        r = torch.where(d2 != 0, (knots[p + 1 : p + 1 + n] - x) / d2.clamp_min(1e-30), 0)
        y = l * y[:, :n] + r * y[:, 1 : n + 1]
    return y


def pose_condition(q0, p, R, stats):
    q0n = (q0 - stats["q0_mean"].to(q0)) / stats["q0_scale"].to(q0)
    if p.shape[-2] == 65:
        p = p[..., list(ANCHORS), :]
    pn = (p - stats["p_mean"].to(p)) / stats["p_scale"].to(p)
    if R.shape[-3] == 65:
        R = R[..., list(ANCHORS), :, :]
    r = R[..., :2].transpose(-1, -2).reshape(*R.shape[:-3], 4, 6)
    rn = (r - stats["r_mean"].to(r)) / stats["r_scale"].to(r)
    return torch.cat((q0n, pn.reshape(*pn.shape[:-2], 12), rn.reshape(*rn.shape[:-2], 24)), dim=-1).float()


def condition_stats(q, p, R):
    def ms(x, floor):
        m = x.mean(0)
        s = x.std(0, unbiased=False).clamp_min(floor)
        return m, s
    q0m, q0s = ms(q[:, 0], 1e-2)
    pm, ps = ms(p[:, list(ANCHORS)], 1e-3)
    rm = R[:, list(ANCHORS)][:, :, :, :2].transpose(-1, -2).reshape(len(R), 4, 6)
    rmean, rscale = ms(rm, 1e-2)
    return dict(q0_mean=q0m, q0_scale=q0s, p_mean=pm, p_scale=ps, r_mean=rmean, r_scale=rscale)


def fit_coefficients(q, basis):
    free_basis = basis[:, 1:]
    pinv = torch.linalg.pinv(free_basis)
    resid = q - basis[:, 0][None, :, None] * q[:, 0][:, None, :]
    coeff = torch.einsum("kt,btj->bkj", pinv, resid)
    recon = torch.einsum("tk,bkj->btj", basis, torch.cat((q[:, 0][:, None, :], coeff), dim=1))
    return coeff, recon


def controls_from_beta(beta, q0, coef_mean, coef_std):
    physical = coef_mean[None, :, :] + coef_std[None, :, :] * beta
    return torch.cat((q0[:, None, :], physical), dim=1)


def trajectory(controls, basis):
    return torch.einsum("tk,bkj->btj", basis, controls)


def load_train_data(device):
    with np.load(ROOT / "data/pose_dataset_eval.npz") as ds:
        q = torch.tensor(ds["q_train"], dtype=torch.float64, device=device)
        p = torch.tensor(ds["p_train"], dtype=torch.float64, device=device)
        R = torch.tensor(ds["R_train"], dtype=torch.float64, device=device)
    return q, p, R


def build_train_state(device):
    q, p, R = load_train_data(device)
    basis = bspline_basis(device)
    coeff, recon = fit_coefficients(q, basis)
    fit_err = float((recon - q).abs().max().item())
    cm, cs = coeff.mean(0), coeff.std(0, unbiased=False).clamp_min(1e-6)
    z = (coeff - cm) / cs
    stats = condition_stats(q, p, R)
    cond = pose_condition(q[:, 0], p, R, stats)
    return {
        "q": q, "p": p, "R": R, "basis": basis, "coef_mean": cm, "coef_std": cs,
        "z": z, "cond": cond, "cond_stats": stats, "fit_err": fit_err,
    }

def gate_is_qualified(path=GATE_PATH):
    if not Path(path).exists():
        return False, "missing"
    try:
        g = json.loads(Path(path).read_text())
    except Exception as e:
        return False, f"unreadable:{e}"
    if g.get("projector") != "ift_projector_h2_bounded":
        return False, "not_h2_gate"
    if not g.get("qualified", False):
        return False, g.get("qualification_reason", "not_qualified")
    for k in ["max_eq_residual", "max_stat_residual", "grad_fd_rel_error"]:
        v = g.get(k)
        if v is None or not np.isfinite(float(v)):
            return False, f"nonfinite:{k}"
    if not bool(g.get("finite_local_convergence", False)):
        return False, "no_finite_local_convergence"
    return True, "qualified"


def _archive_old_gate(path=GATE_PATH):
    p = Path(path)
    if not p.exists():
        return None
    try:
        old = json.loads(p.read_text())
    except Exception:
        old = {"unreadable": True}
    # Archive only if it's not already an H2-bounded gate
    if old.get("projector") == "ift_projector_h2_bounded":
        return None
    ts = time.strftime("%Y%m%d_%H%M%S")
    arch = p.with_name(f"smooth_gate.pre_h2_{ts}.json")
    arch.write_text(json.dumps(old, indent=2) + "\n")
    return str(arch)


def run_projector_gate(device=None, n_samples=8, seed=211):
    """H2 bounded IFT gate: accurate FD on 4-8 interior train samples, eps ~1e-5."""
    import kinematics

    if device is None:
        device = torch.device("cpu")
    cpu = torch.device("cpu")
    archived = _archive_old_gate(GATE_PATH)

    # Lambda must be available for actual H2 gate
    lambda_path = ROOT / "results/lambda_selection.json"
    if not lambda_path.exists():
        gate = {
            "qualified": False,
            "finite_local_convergence": False,
            "projector": "ift_projector_h2_bounded",
            "lambda_path": str(lambda_path),
            "lambda_selected": None,
            "qualification_reason": "missing_lambda_selection",
            "archived_old_gate": archived,
            "note": "H2 bounded gate not run: results/lambda_selection.json unavailable; no false H2 qualification.",
        }
        GATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        GATE_PATH.write_text(json.dumps(gate, indent=2) + "\n")
        return gate

    from ift_projector import Projector, _load_lambda
    lam = _load_lambda(lambda_path)

    with np.load(ROOT / "data/pose_dataset_eval.npz") as ds:
        q = torch.tensor(ds["q_train"][: max(n_samples, 8)], dtype=torch.float64, device=cpu)
        p = torch.tensor(ds["p_train"][: max(n_samples, 8)], dtype=torch.float64, device=cpu)
        R = torch.tensor(ds["R_train"][: max(n_samples, 8)], dtype=torch.float64, device=cpu)
    basis = bspline_basis(cpu)
    coeff, _ = fit_coefficients(q, basis)
    cm, cs = coeff.mean(0), coeff.std(0, unbiased=False).clamp_min(1e-6)
    beta = ((coeff - cm) / cs).clone()
    rng = torch.Generator(device=cpu).manual_seed(seed)
    beta = beta + 0.02 * torch.randn(beta.shape, generator=rng, dtype=torch.float64, device=cpu)
    q0 = q[:, 0]
    target_p = p[:, list(ANCHORS)]
    target_R = R[:, list(ANCHORS)]
    anchor_basis = basis[list(ANCHORS)]
    projector = Projector(anchor_basis, cm, cs, lambda_smooth=lam, lambda_path=lambda_path)

    beta_star, info = projector.project(beta, q0, target_p, target_R, max_iter=20, differentiable=False)
    eq = np.asarray(info["eq_residual"], dtype=float)
    stat = np.asarray(info["stationarity_residual"], dtype=float)
    pos = np.asarray(info["pos_error_m"], dtype=float).reshape(len(beta), -1).max(axis=1)
    rot = np.asarray(info["rot_error_rad"], dtype=float).reshape(len(beta), -1).max(axis=1)
    solve_ok = np.asarray(info["success"], dtype=bool)
    repaired = np.asarray(info.get("repaired_by_qp", np.zeros(len(beta), dtype=bool)), dtype=bool)
    interior = np.asarray(info.get("strictly_interior", np.zeros(len(beta), dtype=bool)), dtype=bool)

    finite_local = bool(np.isfinite(eq).all() and np.isfinite(stat).all() and np.isfinite(pos).all() and np.isfinite(rot).all())
    converged = bool(np.all(solve_ok) and np.all(eq <= 1e-6))

    # Select interior IFT-eligible samples for FD check
    beta_d, info_d = projector.project(beta, q0, target_p, target_R, max_iter=20, differentiable=True)
    ift_ok = np.asarray(info_d.get("ift_applicable", np.zeros(len(beta), dtype=bool)), dtype=bool)
    candidate_idx = [i for i in range(len(beta)) if bool(ift_ok[i])]
    if len(candidate_idx) < 2:
        # fallback to any converged non-repaired interior samples
        candidate_idx = [i for i in range(len(beta)) if bool(solve_ok[i]) and (not bool(repaired[i])) and bool(interior[i])]

    fd_meta = {"n_candidates": int(len(candidate_idx)), "candidate_idx": candidate_idx[:8]}
    grad_finite = False
    rel = float("nan")
    abs_err = float("nan")
    fd_per_sample = []

    if len(candidate_idx) >= 1:
        use_idx = candidate_idx[: min(4, len(candidate_idx))]
        beta_t = beta[use_idx].detach().clone().requires_grad_(True)
        q0_t = q0[use_idx].detach().clone()
        tp_t = target_p[use_idx].detach().clone()
        tr_t = target_R[use_idx].detach().clone()

        def scalar_loss(b):
            b_out, inf = projector.project(b, q0_t, tp_t, tr_t, max_iter=20, differentiable=True)
            controls = controls_from_beta(b_out, q0_t, cm, cs)
            qa = trajectory(controls, basis)[:, list(ANCHORS)]
            pp, RR, _ = kinematics.fk(qa.reshape(-1, 7))
            pp = pp.reshape(len(b), 4, 3)
            RR = RR.reshape(len(b), 4, 3, 3)
            pose_cost = ((pp - tp_t) ** 2).sum() + (kinematics.so3_log(tr_t.transpose(-1, -2) @ RR) ** 2).sum()
            return pose_cost + 1e-3 * (b_out ** 2).sum(), inf

        try:
            loss, inf_loss = scalar_loss(beta_t)
            loss.backward()
            grad_auto = beta_t.grad.detach().clone()
            grad_finite = bool(torch.isfinite(grad_auto).all().item())
            eps = 1e-5
            b0 = beta_t.detach().clone()
            rng_fd = np.random.default_rng(seed)
            flat_idx = rng_fd.choice(b0.numel(), size=min(24, b0.numel()), replace=False)
            fd_vals = torch.zeros(b0.numel(), dtype=b0.dtype)
            auto_flat = grad_auto.detach().reshape(-1)
            for flat in flat_idx:
                idx_np = np.unravel_index(int(flat), b0.shape)
                bp = b0.clone(); bm = b0.clone()
                bp[idx_np] += eps; bm[idx_np] -= eps
                lp, _ = scalar_loss(bp)
                lm, _ = scalar_loss(bm)
                fd_vals[flat] = (lp - lm) / (2 * eps)
            sel = torch.tensor(flat_idx, dtype=torch.long)
            diff = (auto_flat[sel] - fd_vals[sel]).abs()
            denom = auto_flat[sel].abs().clamp_min(1e-6)
            rel = float((diff / denom).max().item())
            abs_err = float(diff.max().item())
            fd_meta["eps"] = eps
            fd_meta["n_fd"] = int(len(flat_idx))
            fd_meta["use_idx"] = use_idx
            fd_meta["ift_applicable_in_fd_subset"] = [bool(x) for x in np.asarray(inf_loss.get("ift_applicable", []), dtype=bool)]
        except Exception as e:
            fd_meta["error"] = str(e)
            grad_finite = False
            rel = float("nan")
            abs_err = float("nan")

    # Mixed criterion: relative error for non-tiny gradients, absolute for near-zero components.
    fd_pass = bool(grad_finite and np.isfinite(rel) and np.isfinite(abs_err) and (rel < 5e-2 or abs_err < 5e-5))
    qualified = bool(finite_local and converged and fd_pass and len(candidate_idx) >= 1)
    gate = {
        "qualified": qualified,
        "finite_local_convergence": bool(finite_local and converged),
        "projector": "ift_projector_h2_bounded",
        "lambda_selected": float(lam),
        "lambda_path": str(lambda_path),
        "n_samples": int(len(beta)),
        "n_ift_eligible": int(np.sum(ift_ok)),
        "max_eq_residual": float(np.nanmax(eq)),
        "max_stat_residual": float(np.nanmax(stat)),
        "max_pos_error_m": float(np.nanmax(pos)),
        "max_rot_error_rad": float(np.nanmax(rot)),
        "all_solve_success": bool(np.all(solve_ok)),
        "all_ift_applicable": bool(np.all(ift_ok)),
        "grad_finite": bool(grad_finite),
        "grad_fd_rel_error": float(rel) if np.isfinite(rel) else None,
        "grad_fd_abs_error": float(abs_err) if np.isfinite(abs_err) else None,
        "gradient_mode": str(info_d.get("gradient_mode", "unknown")),
        "seed": int(seed),
        "fd_check": fd_meta,
        "archived_old_gate": archived,
        "note": "H2 bounded smooth gate: FD check against actual BoundedSmoothSolver+IFT on interior samples (eps=1e-5).",
    }
    gate["fd_pass"] = bool(fd_pass)
    gate["fd_criterion"] = "grad_finite and (rel<5e-2 or abs_err<5e-5)"
    if not qualified:
        reasons = []
        if not finite_local or not converged:
            reasons.append("convergence")
        if not fd_pass:
            reasons.append("fd")
        if len(candidate_idx) < 1:
            reasons.append("no_ift_eligible_samples")
        gate["qualification_reason"] = "+".join(reasons) if reasons else "not_qualified"
    else:
        gate["qualification_reason"] = "qualified"
    GATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    GATE_PATH.write_text(json.dumps(gate, indent=2) + "\n")
    return gate


def ensure_gate():
    ok, reason = gate_is_qualified(GATE_PATH)
    if ok:
        # Also require it's an H2 gate; otherwise re-run
        try:
            g = json.loads(GATE_PATH.read_text())
            if g.get("projector") != "ift_projector_h2_bounded":
                ok = False
                reason = "not_h2_gate"
        except Exception:
            ok = False
            reason = "unreadable"
    if ok:
        return json.loads(GATE_PATH.read_text()), reason
    gate = run_projector_gate(device="cpu", n_samples=8, seed=211)
    ok, reason = gate_is_qualified(GATE_PATH)
    gate["qualification_reason"] = gate.get("qualification_reason", reason)
    GATE_PATH.write_text(json.dumps(gate, indent=2) + "\n")
    return gate, gate.get("qualification_reason", reason)


def anchor_pose_loss_raw(beta, q0, target_q, cm, cs, basis):
    """Raw aux: joint MSE on unknown frames, no projection."""
    beta = beta.double()
    q0 = q0.double()
    target_q = target_q.double()
    controls = controls_from_beta(beta, q0, cm.double(), cs.double())
    pred_q = trajectory(controls, basis.double())[:, list(UNKNOWN_FRAMES)]
    tgt_q = target_q[:, list(UNKNOWN_FRAMES)]
    loss = ((pred_q - tgt_q) ** 2).mean()
    info = {"mode": "raw", "applied": int(beta.shape[0]), "valid_ift": 0, "fallback": int(beta.shape[0]), "masked_fraction": 1.0}
    return loss, info


def anchor_pose_loss_ift(beta, q0, target_q, target_p, target_R, cm, cs, basis, projector):
    """IFT aux: differentiable projection then joint MSE on unknown frames. Fallback to raw for failed samples."""
    beta = beta.double()
    q0 = q0.double()
    target_q = target_q.double()
    tp = target_p.double()
    tr = target_R.double()
    cm = cm.double()
    cs = cs.double()
    basis = basis.double()

    B = beta.shape[0]
    # Try differentiable projection
    try:
        beta_proj, pinfo = projector.project(beta, q0, tp, tr, max_iter=20, differentiable=True)
        success = np.asarray(pinfo.get("success", np.ones(B, dtype=bool)), dtype=bool)
    except Exception as e:
        # fallback all
        loss_raw, _ = anchor_pose_loss_raw(beta, q0, target_q, cm, cs, basis)
        info = {"mode": "ift", "applied": B, "valid_ift": 0, "fallback": B, "masked_fraction": 1.0, "error": str(e)[:200]}
        return loss_raw, info

    failed = ~success
    if failed.all():
        loss_raw, _ = anchor_pose_loss_raw(beta, q0, target_q, cm, cs, basis)
        info = {"mode": "ift", "applied": B, "valid_ift": 0, "fallback": B, "masked_fraction": 1.0}
        return loss_raw, info

    # Compute loss: for successful samples use beta_proj (with grads), for failed use raw beta (no grads contribution from proj)
    # Build a mixed beta that is differentiable only through successful ones
    controls_proj = controls_from_beta(beta_proj, q0, cm, cs)
    pred_q_proj = trajectory(controls_proj, basis)[:, list(UNKNOWN_FRAMES)]
    tgt_q = target_q[:, list(UNKNOWN_FRAMES)]
    if (~failed).any() and failed.any():
        # mixed: use proj loss on success set scaled? simpler: compute mean over all but weight - easier: compute two losses
        mask_s = torch.as_tensor(success, device=beta.device)
        # loss on all using beta_proj gives grads to beta_proj path; but failed samples should not use proj grads
        # approximate: use beta_proj for all in forward value but detach failed portion's effect? Or just compute on success count
        loss_s = ((pred_q_proj[mask_s] - tgt_q[mask_s]) ** 2).mean() if mask_s.any() else torch.tensor(0.0, device=beta.device)
        # fallback raw on failed
        beta_f = beta[~mask_s]
        q0_f = q0[~mask_s]
        tgt_f = target_q[~mask_s]
        controls_f = controls_from_beta(beta_f, q0_f, cm, cs)
        pred_q_f = trajectory(controls_f, basis)[:, list(UNKNOWN_FRAMES)]
        loss_f = ((pred_q_f - tgt_f) ** 2).mean() if (~mask_s).any() else torch.tensor(0.0, device=beta.device)
        ns = int(mask_s.sum().item()); nf = int((~mask_s).sum().item())
        loss = (loss_s * ns + loss_f * nf) / max(ns + nf, 1)
        info = {"mode": "ift", "applied": B, "valid_ift": ns, "fallback": nf, "masked_fraction": float(nf / B)}
    elif (~failed).any():
        loss = ((pred_q_proj - tgt_q) ** 2).mean()
        info = {"mode": "ift", "applied": B, "valid_ift": B, "fallback": 0, "masked_fraction": 0.0}
    else:
        loss_raw, _ = anchor_pose_loss_raw(beta, q0, target_q, cm, cs, basis)
        info = {"mode": "ift", "applied": B, "valid_ift": 0, "fallback": B, "masked_fraction": 1.0}
    return loss, info


def make_optimizer(net, lr=LR, weight_decay=WEIGHT_DECAY):
    return torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)


def distillation_loss(v_pred, v_ref):
    return ((v_pred - v_ref.detach()) ** 2).mean()


def train_arm(arm, state, args, device, log_path):
    from ift_projector import Projector

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    ck_base = torch.load(BASE_CKPT, map_location=device, weights_only=False)
    net = load_dit_from_checkpoint(ck_base, device)
    net.train()
    v_ref = load_dit_from_checkpoint(ck_base, device)
    for p in v_ref.parameters():
        p.requires_grad_(False)
    v_ref.eval()

    opt = make_optimizer(net, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.updates)

    basis = state["basis"].to(device)
    cm, cs = state["coef_mean"].to(device), state["coef_std"].to(device)
    z = state["z"].to(device)
    cond = state["cond"].to(device)
    q = state["q"].to(device)
    p = state["p"].to(device)
    R = state["R"].to(device)
    anchor_basis = basis[list(ANCHORS)]
    projector = Projector(anchor_basis, cm, cs)

    # Paired draw plan (same for both arms given same seed and order)
    draw_rng = torch.Generator(device=device).manual_seed(args.seed)
    draw_plan = []
    for _ in range(args.updates):
        idx = torch.randint(len(q), (args.batch,), generator=draw_rng, device=device)
        t = torch.rand(args.batch, generator=draw_rng, device=device)
        x0 = torch.randn((args.batch, N_FREE, 7), generator=draw_rng, device=device, dtype=torch.float32)
        draw_plan.append((idx, t, x0))

    history = []
    t0 = time.time()
    valid_ift_total = 0
    fallback_total = 0
    aux_applied_total = 0

    for step, (idx, t, x0) in enumerate(draw_plan):
        x1 = z[idx].float()
        cond_b = cond[idx].float()
        q0_b = q[idx, 0].double()
        tp_b = p[idx][:, list(ANCHORS)].double()
        tr_b = R[idx][:, list(ANCHORS)].double()

        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        opt.zero_grad(set_to_none=True)
        v_pred = net(xt.float(), t.float(), cond_b)
        fm_loss = ((v_pred - (x1 - x0)) ** 2).mean()
        with torch.no_grad():
            v_ref_pred = v_ref(xt.float(), t.float(), cond_b)
        d_loss = distillation_loss(v_pred, v_ref_pred)

        aux_loss = torch.tensor(0.0, device=device)
        aux_info = {"mode": arm, "applied": 0, "valid_ift": 0, "fallback": 0, "masked_fraction": 0.0}
        high_mask = t >= args.high_t
        if high_mask.any():
            xhat = xt + (1 - t[:, None, None]) * v_pred  # predicted x1 (float)
            xhat_h = xhat[high_mask].double()
            q0_h = q0_b[high_mask]
            tq_h = q[idx][high_mask].double()
            tp_h = tp_b[high_mask]
            tr_h = tr_b[high_mask]
            if arm == "pre":
                aux, ainfo = anchor_pose_loss_raw(xhat_h, q0_h, tq_h, cm, cs, basis)
            else:  # ift
                aux, ainfo = anchor_pose_loss_ift(xhat_h, q0_h, tq_h, tp_h, tr_h, cm, cs, basis, projector)
            aux_loss = aux
            aux_info = ainfo
            valid_ift_total += int(ainfo.get("valid_ift", 0))
            fallback_total += int(ainfo.get("fallback", 0))
            aux_applied_total += int(ainfo.get("applied", 0))

        loss = fm_loss + args.distill_weight * d_loss + args.aux_weight * aux_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite loss at step {step} arm {arm}: {loss}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
        opt.step()
        sched.step()

        rec = {
            "event": "step",
            "arm": arm,
            "step": step + 1,
            "loss": float(loss.detach().cpu().item()),
            "fm_loss": float(fm_loss.detach().cpu().item()),
            "distill_loss": float(d_loss.detach().cpu().item()),
            "aux_loss": float(aux_loss.detach().cpu().item()) if torch.is_tensor(aux_loss) else float(aux_loss),
            "aux_applied": aux_info.get("applied", 0),
            "aux_valid_ift": aux_info.get("valid_ift", 0),
            "aux_fallback": aux_info.get("fallback", 0),
            "aux_masked_fraction": aux_info.get("masked_fraction", 0.0),
            "seconds": time.time() - t0,
        }
        history.append(rec)
        if (step + 1) % 50 == 0 or step == 0 or (step + 1) == args.updates:
            log(rec, log_path)

    stats_cpu = {k: v.detach().cpu() for k, v in state["cond_stats"].items()}
    ck_out = dict(ck_base)
    ck_out.update({
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "tokens": int(ck_base.get("tokens", N_FREE)),
        "cond_dim": int(ck_base.get("cond_dim", 43)),
        "basis": basis.detach().cpu(),
        "coef_mean": cm.detach().cpu(),
        "coef_std": cs.detach().cpu(),
        "cond_stats": stats_cpu,
        "config": vars(args),
        "parameter_count": sum(x.numel() for x in net.parameters()),
        "fit_err_max_rad": state["fit_err"],
        "anchors": list(ANCHORS),
        "source": f"finetune_smooth.py:{arm} from base_seed211.pt",
        "finetune": {
            "arm": arm,
            "base_checkpoint": str(BASE_CKPT),
            "updates": args.updates,
            "batch": args.batch,
            "seed": args.seed,
            "high_t": args.high_t,
            "aux_weight": args.aux_weight,
            "distill_weight": args.distill_weight,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "aux_valid_ift_total": int(valid_ift_total),
            "aux_fallback_total": int(fallback_total),
            "aux_applied_total": int(aux_applied_total),
            "aux_ift_fraction": float(valid_ift_total / max(aux_applied_total, 1)),
        },
    })
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck_out, out)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    summary = {
        "event": "saved",
        "arm": arm,
        "output": str(out),
        "sha256": sha,
        "seconds": time.time() - t0,
        "final_loss": history[-1]["loss"] if history else None,
        "aux_ift_fraction": ck_out["finetune"]["aux_ift_fraction"],
        "aux_valid_ift_total": valid_ift_total,
        "aux_fallback_total": fallback_total,
    }
    log(summary, log_path)
    return summary, history


def run_sampling(checkpoint, method_tag, seed, output, batch=256, log_path=None):
    cmd = [
        PYTHON, str(ROOT / "sample.py"),
        "--checkpoint", str(checkpoint),
        "--method", method_tag,
        "--seed", str(seed),
        "--split", "test",
        "--draws", str(SAMPLE_DRAWS),
        "--batch", str(batch),
        "--steps", str(SAMPLE_STEPS),
        "--max-iter", "20",
        "--output", str(output),
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    log({"event": "sample_start", "method_tag": method_tag, "checkpoint": str(checkpoint), "cmd": " ".join(cmd)}, log_path)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    rec = {
        "event": "sample_done",
        "method_tag": method_tag,
        "checkpoint": str(checkpoint),
        "returncode": proc.returncode,
        "stdout_tail": (proc.stdout or "")[-2000:],
        "stderr_tail": (proc.stderr or "")[-2000:],
    }
    log(rec, log_path)
    if proc.returncode != 0:
        raise RuntimeError(f"sampling failed for {method_tag}: {(proc.stderr or '')[-1000:]}")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["pre", "ift", "both"], default="both")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--grad-clip", type=float, default=GRAD_CLIP)
    ap.add_argument("--aux-weight", type=float, default=AUX_WEIGHT)
    ap.add_argument("--distill-weight", type=float, default=DISTILL_WEIGHT)
    ap.add_argument("--high-t", type=float, default=HIGH_T)
    ap.add_argument("--output", default=None)
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument("--sample", action="store_true", help="Run sampling after training to produce raw_*.npz")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log", default="logs/finetune_smooth.log")
    args = ap.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    torch.set_num_threads(4)
    log_path = ROOT / args.log
    log({"event": "start", "args": vars(args), "device": str(device)}, log_path)

    # Wait for lambda selection if missing (CPU-safe polling). Needed for actual H2 gate/training.
    lambda_path = ROOT / "results/lambda_selection.json"
    wait_seconds = int(os.environ.get("IFT_WAIT_LAMBDA_SECONDS", "7200"))
    waited = 0
    while not lambda_path.exists() and waited < wait_seconds:
        log({"event": "wait_lambda", "waited_s": waited, "path": str(lambda_path)}, log_path)
        time.sleep(min(60, wait_seconds - waited))
        waited += min(60, wait_seconds - waited)
    if not lambda_path.exists():
        log({"event": "lambda_missing", "waited_s": waited, "path": str(lambda_path)}, log_path)

    gate, gate_reason = ensure_gate()
    log({"event": "gate", "qualified": gate.get("qualified"), "reason": gate_reason, "path": str(GATE_PATH),
         "lambda_selected": gate.get("lambda_selected"), "projector": gate.get("projector")}, log_path)
    if args.gate_only:
        return

    state = build_train_state(device)
    arms = [args.arm] if args.arm != "both" else ["pre", "ift"]

    summaries = []
    for arm in arms:
        if args.output and args.arm != "both":
            out_ckpt = args.output
        else:
            out_ckpt = f"checkpoints/{arm}_seed{args.seed}.pt"
        run_args = copy.deepcopy(args)
        run_args.output = out_ckpt
        summary, _ = train_arm(arm, state, run_args, device, log_path)
        summaries.append(summary)

        if args.sample:
            # produce raw_ift_seed211.npz / raw_pre_seed211.npz (bypass projection)
            tag = "ift" if arm == "ift" else "pre"
            raw_out = ROOT / f"predictions/raw_{tag}_seed{args.seed}.npz"
            run_sampling(ROOT / out_ckpt, "soft_fm", args.seed, raw_out, batch=256, log_path=log_path)

    log({"event": "done", "summaries": summaries, "gate_qualified": gate.get("qualified")}, log_path)


if __name__ == "__main__":
    main()

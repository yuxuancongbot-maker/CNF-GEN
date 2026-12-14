"""Base conditional flow matching on 23 normalized clamped-B-spline tokens.

Condition = q0 (7) + four anchor positions (12) + four continuous 6D rotation
representations (24) = 43. No future joints are used. This module deliberately
imports only the DiT model, so base training runs independently of the solver,
kinematics, sampling and fine-tuning code.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from franka_paths import POSE_DATASET, input_file
from model import DiT

ROOT = Path(__file__).resolve().parent
ANCHORS = (16, 32, 48, 64)
N_FREE = 23


def bspline_basis(device):
    """Clamped cubic B-spline basis: knots [0x4, 1/21..20/21, 1x4], (65,24)."""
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
    """Build the (...,43) pose condition from q0, anchors, and rotations."""
    q0 = (q0 - stats["q0_mean"].to(q0)) / stats["q0_scale"].to(q0)
    if p.shape[-2] == 65:  # full per-frame array -> keep only the four anchors
        p = p[..., list(ANCHORS), :]
    p = (p - stats["p_mean"].to(p)) / stats["p_scale"].to(p)
    if R.shape[-3] == 65:
        R = R[..., list(ANCHORS), :, :]
    r = R[..., :2].transpose(-1, -2).reshape(*R.shape[:-3], 4, 6)
    r = (r - stats["r_mean"].to(r)) / stats["r_scale"].to(r)
    return torch.cat((q0, p.reshape(*p.shape[:-2], 12), r.reshape(*r.shape[:-2], 24)), dim=-1).float()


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
    """Fit 24 controls per clip with control 0 clamped to q0; return 23 free."""
    free_basis = basis[:, 1:]  # (65,23)
    pinv = torch.linalg.pinv(free_basis)  # (23,65)
    resid = q - basis[:, 0][None, :, None] * q[:, 0][:, None, :]
    coeff = torch.einsum("kt,btj->bkj", pinv, resid)
    recon = torch.einsum("tk,bkj->btj", basis, torch.cat((q[:, 0][:, None, :], coeff), dim=1)) + 0
    return coeff, recon


def controls_from_beta(beta, q0, coef_mean, coef_std):
    """Decode normalized free coefficients to physical clamped controls.

    ``beta`` is the (B,23,7) normalized free block (``z = (physical - mean) / std``);
    control 0 of the 24-control vector stays clamped to ``q0``.  Physical control
    ``k = coef_mean[k] + coef_std[k] * beta[k]``.  Simple broadcasting then the
    control-vector layout; no solver involvement.
    """
    physical = coef_mean[None, :, :] + coef_std[None, :, :] * beta
    return torch.cat((q0[:, None, :], physical), dim=1)


def trajectory(controls, basis):
    """Map physical clamped-B-spline controls (B,24,7) to joint grids (B,65,7).

    ``controls[b, k, j]`` is joint ``j`` of control ``k`` (control 0 = q0); the
    grid is the exact B-spline evaluation via an einsum over the design matrix.
    """
    return torch.einsum("tk,bkj->btj", basis, controls)


def train(args):
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    with np.load(POSE_DATASET) as ds:
        q = torch.tensor(ds["q_train"], dtype=torch.float64, device=device)
        p = torch.tensor(ds["p_train"], dtype=torch.float64, device=device)
        R = torch.tensor(ds["R_train"], dtype=torch.float64, device=device)
        qv = torch.tensor(ds["q_val"], dtype=torch.float64, device=device)
        pv = torch.tensor(ds["p_val"], dtype=torch.float64, device=device)
        Rv = torch.tensor(ds["R_val"], dtype=torch.float64, device=device)

    basis = bspline_basis(device)
    coeff, recon = fit_coefficients(q, basis)
    fit_err = float((recon - q).abs().max().item())
    cm, cs = coeff.mean(0), coeff.std(0, unbiased=False).clamp_min(1e-6)
    z = (coeff - cm) / cs
    stats = condition_stats(q, p, R)
    cond = pose_condition(q[:, 0], p, R, stats)

    net = DiT(tokens=N_FREE, cond_dim=43).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    count = sum(x.numel() for x in net.parameters())
    start = time.time()
    print(
        json.dumps(
            dict(
                event="config",
                params=count,
                train_clips=len(q),
                fit_err_max_rad=fit_err,
                batch=args.batch,
                steps=args.steps,
                seed=args.seed,
                cond_dim=43,
                tokens=N_FREE,
            )
        ),
        flush=True,
    )
    for step in range(args.steps):
        idx = torch.randint(len(q), (args.batch,), device=device)
        x1 = z[idx].float()
        x0 = torch.randn_like(x1)
        t = torch.rand(len(idx), device=device)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        opt.zero_grad(set_to_none=True)
        pred = net(xt, t, cond[idx])
        loss = ((pred - (x1 - x0)) ** 2).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step + 1 == args.steps:
            print(json.dumps(dict(step=step + 1, loss=loss.item(), seconds=time.time() - start)), flush=True)

    stats_cpu = {k: v.detach().cpu() for k, v in stats.items()}
    ck = dict(
        model={k: v.detach().cpu() for k, v in net.state_dict().items()},
        tokens=N_FREE,
        cond_dim=43,
        basis=basis.detach().cpu(),
        coef_mean=cm.detach().cpu(),
        coef_std=cs.detach().cpu(),
        cond_stats=stats_cpu,
        config=vars(args),
        parameter_count=count,
        fit_err_max_rad=fit_err,
        anchors=list(ANCHORS),
        source="motion_field_icml_20261202/model/dit.py Block, adapted to 43-dim pose condition",
    )
    out = ROOT / args.output
    out.parent.mkdir(exist_ok=True, parents=True)
    torch.save(ck, out)
    print(
        json.dumps(dict(event="saved", output=str(out), sha256=hashlib.sha256(out.read_bytes()).hexdigest())),
        flush=True,
    )


FIT_WEIGHT = 1.0  # unit-normalized demonstration fit loss weight (pre / post projection)


def finetune(args, prior: str, output: str, post_projection: bool):
    """Equal-budget fine-tune from a prior checkpoint (same budget as base).

    Same prior, adapter capacity, update count, velocity supervision and
    stopping rule as the base run; only the demonstration-fit reference differs:
    raw normalized demo coefficients before the FP64 projection (``pre``) or the
    projected clean coefficients (``post``).  The trajectory loss is therefore
    placed before or after the projection while the FM velocity supervision is
    retained.
    """
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    ck = torch.load(input_file(prior), map_location=device, weights_only=False)
    net = DiT(tokens=int(ck.get("tokens", N_FREE)), cond_dim=int(ck.get("cond_dim", 43))).to(device)
    net.load_state_dict(ck["model"])
    stats = ck["cond_stats"]
    stats = {k: torch.as_tensor(v, dtype=torch.float64, device=device) for k, v in stats.items()}
    basis = torch.as_tensor(ck["basis"], dtype=torch.float64, device=device)
    cm = torch.as_tensor(ck["coef_mean"], dtype=torch.float64, device=device)
    cs = torch.as_tensor(ck["coef_std"], dtype=torch.float64, device=device)
    with np.load(POSE_DATASET) as ds:
        q = torch.tensor(ds["q_train"], dtype=torch.float64, device=device)
        p = torch.tensor(ds["p_train"], dtype=torch.float64, device=device)
        R = torch.tensor(ds["R_train"], dtype=torch.float64, device=device)
    coeff, recon = fit_coefficients(q, basis)
    fit_err = float((recon - q).abs().max())
    z = (coeff - cm) / cs
    stats2 = condition_stats(q, p, R)
    cond = pose_condition(q[:, 0], p, R, stats2)

    beta_ref_all = None
    if post_projection:
        from projection import Projector

        proj = Projector(basis[list(ANCHORS), :], cm, cs)
        refs = []
        with torch.no_grad():
            for lo in range(0, len(q), args.batch):
                hi = min(lo + args.batch, len(q))
                refs.append(
                    proj.project(z[lo:hi], q[lo:hi, 0], p[lo:hi][:, list(ANCHORS)], R[lo:hi][:, list(ANCHORS)],
                                max_iter=20)[0]
                )
        beta_ref_all = torch.cat(refs, dim=0)

    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    count = sum(x.numel() for x in net.parameters())
    start = time.time()
    print(
        json.dumps(
            dict(
                event="config",
                params=count,
                train_clips=len(q),
                batch=args.batch,
                steps=args.steps,
                seed=args.seed,
                cond_dim=43,
                tokens=N_FREE,
                finetune=True,
                post_projection=post_projection,
                prior=prior,
            )
        ),
        flush=True,
    )
    for step in range(args.steps):
        idx = torch.randint(len(q), (args.batch,), device=device)
        beta_ref = beta_ref_all[idx].float() if post_projection else z[idx].float()
        x1 = beta_ref
        x0 = torch.randn_like(x1)
        t = torch.rand(len(idx), device=device)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        opt.zero_grad(set_to_none=True)
        pred = net(xt, t, cond[idx])
        loss = ((pred - (x1 - x0)) ** 2).mean()
        beta_hat = x0 + t[:, None, None] * pred
        loss = loss + FIT_WEIGHT * ((beta_hat - beta_ref) ** 2).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step + 1 == args.steps:
            print(json.dumps(dict(step=step + 1, loss=loss.item(), seconds=time.time() - start)), flush=True)

    stats_cpu = {k: v.detach().cpu() for k, v in stats.items()}
    ck = dict(
        model={k: v.detach().cpu() for k, v in net.state_dict().items()},
        tokens=N_FREE,
        cond_dim=43,
        basis=basis.detach().cpu(),
        coef_mean=cm.detach().cpu(),
        coef_std=cs.detach().cpu(),
        cond_stats=stats_cpu,
        config=vars(args),
        parameter_count=count,
        fit_err_max_rad=fit_err,
        anchors=list(ANCHORS),
        source="motion_field_icml_20261202/model/dit.py Block, adapted to 43-dim pose condition; finetune",
    )
    out = ROOT / output
    out.parent.mkdir(exist_ok=True, parents=True)
    torch.save(ck, out)
    print(
        json.dumps(dict(event="saved", output=str(out), sha256=hashlib.sha256(out.read_bytes()).hexdigest())),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=211)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--output", default="checkpoints/base_seed211.pt")
    ap.add_argument("--finetune", action="store_true", help="fine-tune from the prior instead of base training")
    ap.add_argument("--prior", default="checkpoints/base_seed211.pt")
    ap.add_argument("--post-projection", action="store_true",
                    help="FT trajectory loss placed after the FP64 projection (pre: before)")
    args = ap.parse_args()
    if args.finetune:
        finetune(args, prior=args.prior, output=args.output, post_projection=bool(args.post_projection))
    else:
        train(args)

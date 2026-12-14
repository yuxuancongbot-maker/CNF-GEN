"""Sample a base/fine-tuned FM checkpoint into predictions/*.npz.

The solver/kinematics modules are imported lazily inside the sampling path, so
base training (train.py) and this module never create an import cycle and the
base prior can be produced before the solver is available.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from franka_paths import POSE_DATASET, input_file
from model import load_dit_from_checkpoint
from train import ANCHORS, controls_from_beta, pose_condition, trajectory

ROOT = Path(__file__).resolve().parent
STEPS = 50
DEFAULT_BATCH = 256


def load_data(split):
    with np.load(POSE_DATASET) as ds:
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


def integrate(net, x, cond, steps=STEPS, method="frozen_alg2"):
    """Shared 50-step Euler sampler; same noise and schedule across methods."""
    n = len(x)
    for i in range(steps):
        t = torch.full((n,), i / steps, device=x.device)
        v = net(x, t, cond)
        x = x + v / steps
    return x


def _is_numeric(v):
    if torch.is_tensor(v):
        return True
    if isinstance(v, bool) or isinstance(v, str):
        return False
    if isinstance(v, (int, float, np.integer, np.floating)):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype.kind in "fiu"
    return False


def generate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    ck = torch.load(input_file(args.checkpoint), map_location=device, weights_only=False)
    net = load_dit_from_checkpoint(ck, device)
    stats = ck["cond_stats"]
    stats = {k: torch.as_tensor(v, dtype=torch.float64, device=device) for k, v in stats.items()}
    basis = torch.as_tensor(ck["basis"], dtype=torch.float64, device=device)
    cm = torch.as_tensor(ck["coef_mean"], dtype=torch.float64, device=device)
    cs = torch.as_tensor(ck["coef_std"], dtype=torch.float64, device=device)

    q, p, R, episode, start = load_data(args.split)
    n, draws = len(q), args.draws
    cond = make_condition(q[:, 0], p, R, stats, device)
    cond = cond.repeat_interleave(draws, dim=0)
    g = torch.Generator(device=device).manual_seed(args.seed)
    noise = torch.randn((n * draws, 23, 7), generator=g, device=device, dtype=torch.float32)
    q0 = torch.as_tensor(q[:, 0], dtype=torch.float64, device=device).repeat_interleave(draws, dim=0)
    target_p = torch.as_tensor(p, dtype=torch.float64, device=device).repeat_interleave(draws, dim=0)
    target_R = torch.as_tensor(R, dtype=torch.float64, device=device).repeat_interleave(draws, dim=0)

    use_projection = args.method != "soft_fm"
    if use_projection:
        from projection import Projector  # lazy: solver owned separately by kinematics
        # Anchor design matrix (4,24) at frames [16, 32, 48, 64]; rows of the
        # full (65,24) design matrix at the anchor frames are identical.
        anchor_basis = basis[list(ANCHORS), :]
        projector = Projector(anchor_basis, cm, cs)

    betas = []
    raw_betas = []
    diags = []
    started = time.time()
    solver_seconds = 0.0
    with torch.no_grad():
        for lo in range(0, n * draws, args.batch):
            hi = min(lo + args.batch, n * draws)
            x = noise[lo:hi].clone()
            if args.method == "zero_prior":
                x = torch.zeros_like(x, dtype=torch.float64)
            else:
                x = integrate(net, x, cond[lo:hi], steps=args.steps)
                if args.method == "fk_grad_fm":
                    x = fk_guided_refine(x, q0[lo:hi], target_p[lo:hi], target_R[lo:hi], cm, cs, basis)
                x = x.double()
            # Raw pre-projection arm: FM integrated coefficients before the FP64 solve.
            raw_betas.append(x.detach().clone().cpu())
            if use_projection:
                t_solver = time.time()
                x, diag = projector.project(
                    x, q0[lo:hi], target_p[lo:hi], target_R[lo:hi], max_iter=args.max_iter
                )
                diags.append((lo, hi, diag))
                solver_seconds = solver_seconds + (time.time() - t_solver)
            betas.append(x.cpu())
    beta = torch.cat(betas, dim=0)
    beta_raw = torch.cat(raw_betas, dim=0)
    tm = time.time() - started
    controls = controls_from_beta(beta.to(device), q0, cm, cs)
    qhat = trajectory(controls, basis)
    q_arr = qhat.cpu().numpy().reshape(n, draws, 65, 7)
    controls_arr = controls.cpu().numpy().reshape(n, draws, 24, 7)

    numeric_diag_keys = sorted({
        k for _, _, d in diags for k in d
        if isinstance(k, str) and _is_numeric(d[k])
    }) if diags else []
    diag_all = {}
    for k in numeric_diag_keys:
        vals = []
        for _, _, d in diags:
            v = d[k]
            arr = v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v, dtype=float)
            vals.append(np.atleast_1d(arr))
        arr = np.concatenate(vals) if vals else np.zeros(0)
        diag_all[k] = float(np.mean(arr)) if arr.size else None
    diag_all["max_iter"] = args.max_iter
    solver_flat = {}
    for _, _, d in diags:
        for k in numeric_diag_keys:
            v = d[k]
            arr = v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v, dtype=float)
            arr = np.atleast_1d(np.asarray(arr, dtype=float))
            solver_flat.setdefault(f"solver_{k}", []).append(arr)
    solver_arrays = {k: np.concatenate(v, axis=0) for k, v in solver_flat.items()}
    # Diagnostics only: no silent clipping of out-of-range trajectories.
    jnt_range = np.array([[-2.9671, 2.9671], [-1.8326, 1.8326], [-2.9671, 2.9671],
                          [-3.1416, 0.0873], [-2.9671, 2.9671], [-3.7525, 2.1817],
                          [-2.9671, 2.9671]])
    violation = ((q_arr < jnt_range[None, None, None, :, 0]) |
                 (q_arr > jnt_range[None, None, None, :, 1])).any(axis=-1).mean()

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        q=q_arr,
        controls=controls_arr,
        beta_raw=beta_raw.cpu().numpy(),
        episode_id=episode,
        start_frame=start,
        draw_id=np.arange(draws),
        method=args.method,
        seed=args.seed,
        basis_kind="clamped_bspline24",
        **{k: v for k, v in solver_arrays.items()},
    )
    meta = dict(
        method=args.method,
        seed=args.seed,
        checkpoint=args.checkpoint,
        checkpoint_sha256=hashlib.sha256(input_file(args.checkpoint).read_bytes()).hexdigest(),
        prediction_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        split=args.split,
        draws=draws,
        steps=args.steps,
        noise_seed=args.seed,
        noise_pairing="shared (clip,draw) master noise across all methods for a seed",
        sampling_seconds=tm,
        solver_seconds=float(solver_seconds),
        solver_arrays={k: {"shape": list(map(int, v.shape)), "mean": float(v.mean()) if v.size else None}
                       for k, v in sorted(solver_arrays.items())},
        raw_preprojection_arm=True,
        raw_preprojection_beta_norm=float(torch.linalg.norm(beta_raw.to(device) - beta.to(device))),
        joint_limit_violation_fraction=float(violation),
        controls_are_physical_radians=True,
    )
    (out.with_suffix(".json")).write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(dict(output=str(out), seconds=tm, solver_seconds=float(solver_seconds),
                         diagnostics=diag_all, violation=float(violation))), flush=True)


def fk_guided_refine(x, q0, target_p, target_R, cm, cs, basis):
    """Soft FK-gradient control arm: finite-difference pose-cost descent."""
    from kinematics import fk, so3_log

    with torch.enable_grad():
        w = x.detach().requires_grad_(True)
        controls = controls_from_beta(w, q0, cm, cs)
        qa = trajectory(controls, basis)[:, [16, 32, 48, 64]]
        p, R, _ = fk(qa)
        cost = ((p - target_p) ** 2).sum() + (so3_log(target_R.transpose(-1, -2) @ R) ** 2).sum()
        grad = torch.autograd.grad(cost, w)[0]
    return (x.double() - 1e-4 * grad.double()).float()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--method", required=True,
                    choices=["frozen_alg2", "finetune_alg2", "alg12", "finetune_pre", "finetune_post", "soft_fm", "fk_grad_fm", "zero_prior", "pre", "ift"])
    ap.add_argument("--seed", type=int, default=211)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--output", required=True)
    generate(ap.parse_args())

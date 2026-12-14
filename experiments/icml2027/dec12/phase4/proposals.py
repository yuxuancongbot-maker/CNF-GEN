"""Batched proposals for a single episode, including model and device latency."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from franka_paths import FULL as S
import sample  # noqa: E402
import train  # noqa: E402


@torch.inference_mode()
def main():
    ck = torch.load(
        S / "checkpoints/base_seed211.pt", map_location="cpu", weights_only=False
    )
    net = sample.load_dit_from_checkpoint(ck, "cuda")
    stats = {
        k: torch.as_tensor(v, dtype=torch.float64) for k, v in ck["cond_stats"].items()
    }
    cm, cs, basis = [
        torch.as_tensor(ck[k], dtype=torch.float64)
        for k in ("coef_mean", "coef_std", "basis")
    ]
    trainq, trainp, trainr, *_ = sample.load_data("train")
    u = sample.make_condition(trainq[:, 0], trainp, trainr, stats, "cpu").double()
    x = torch.column_stack([u, torch.ones(len(u))])
    y = train.fit_coefficients(torch.as_tensor(trainq, dtype=torch.float64), basis)[
        0
    ].flatten(1)
    assert y.shape == (1841, 161)
    beta = torch.linalg.lstsq(x, y, driver="gelsd").solution
    residual = y - x @ beta
    chol = torch.linalg.cholesky(
        residual.T @ residual / (len(y) - 1) + 1e-10 * torch.eye(161, dtype=y.dtype)
    )
    q, p, r, ep, _ = sample.load_data("test")
    with np.load(S / "data/pose_dataset_eval.npz") as src:
        clips = src["physics_test_indices"][:100].astype(int)
    assert len(set(ep[clips])) == 100
    result = []
    print(
        "Training examples",
        len(y),
        "test",
        len(clips),
        torch.cuda.get_device_name(),
        flush=True,
    )
    for j, i in enumerate(clips):
        start = perf_counter()
        z = np.tile(q[i, 0], (1, 24, 1))
        zt = perf_counter() - start
        start = perf_counter()
        noise = torch.randn(
            (10, 23, 7), generator=torch.Generator().manual_seed(4211 + int(i))
        )
        cond = sample.make_condition(
            q[i : i + 1, 0], p[i : i + 1], r[i : i + 1], stats, "cpu"
        )
        q0 = torch.as_tensor(q[i, 0], dtype=torch.float64).expand(10, -1)
        common = perf_counter() - start
        start = perf_counter()
        coeff = (
            torch.column_stack([cond.double(), torch.ones(1)]) @ beta
            + noise.double().flatten(1) @ chol.T
        )
        gauss = torch.cat((q0[:, None], coeff.view(10, 23, 7)), 1).numpy()
        gt = common + perf_counter() - start
        start = perf_counter()
        steps = sample.integrate(
            net, noise.cuda(), cond.cuda().expand(10, -1), steps=50
        )
        fm = train.controls_from_beta(steps.cpu().double(), q0, cm, cs).numpy()
        ft = common + perf_counter() - start
        result.append((z, gauss, fm, [zt, gt, ft]))
        if j % 20 == 0:
            print("proposal", j, ft, flush=True)
    zero, g, f, t = [np.stack(a) for a in zip(*result)]
    np.savez(
        "proposals.npz",
        zero=zero,
        gauss=g,
        fm=f,
        seconds=t,
        clips=clips,
        episodes=ep[clips],
    )


if __name__ == "__main__":
    main()

"""Matched full-budget fits. Capture only loss and backward, never optimizer state or RNG."""

import hashlib
import os
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
import inputs as src


def fingerprint(net):
    h = hashlib.sha256()
    for p in net.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def setup(data, tau):
    h, c, b, e = data
    mean = c.mean(0)
    std = c.std(0).clip(1e-6)
    w = np.sqrt(std**2 + tau**2)

    def arr(x):
        return torch.as_tensor(x, device="cuda", dtype=torch.float64)

    x = arr((c - mean) / w).float()
    obs = arr(b).float()
    hw = arr(h * w[None])
    q, r = torch.linalg.qr(hw.T)
    y = arr(b.astype(float) - (h @ mean)[None])
    return (
        mean,
        std,
        w,
        (
            x,
            obs,
            arr(c),
            arr(np.maximum(e, 1e-30)),
            arr(mean),
            arr(w),
            arr(h).float(),
            hw,
            q,
            r,
            y,
        ),
    )


def fit(work, seed, arch, arm, data, meta=None):
    name = f"{arch}_{arm}"
    out = work / (name + ".pt")
    if out.exists():
        print("Completed", name, out, flush=True)
        return
    tau = 0.0 if arch == "darcy" else 0.1
    gw = {"soft": 0.0, "hybrid": 1.0}.get(arm, 20.0)
    lr, steps = (
        (0.0008, 40000)
        if arch == "mlp"
        else (0.0005, 25000 if arch == "sdit" else 30000)
    )
    net = src.network(arch, seed)
    net.train()
    initial = fingerprint(net)
    mean, std, w, arrays = setup(data, tau)
    x, b, c, e, m, scale, h32, hw, q, r, y = arrays
    m32 = m.float()
    s32 = scale.float()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=2e-5)
    gen = torch.Generator().manual_seed(seed + 1)
    dev = torch.Generator(device="cuda").manual_seed(seed + 2)
    assert len(x) == 9000
    idxs = torch.stack(
        [torch.randint(0, len(x), (128,), generator=gen) for _ in range(steps)]
    ).cuda()
    idx = torch.empty_like(idxs[0])
    noise = torch.empty(128, x.size(1), device="cuda")
    t = torch.empty(128, device="cuda")

    def backward():
        target = x[idx]
        interp = (1 - t[:, None]) * noise + t[:, None] * target
        pred = net(interp, t, b[idx])
        flow = F.mse_loss(pred, target - noise)
        clean = interp + (1 - t[:, None]) * pred
        soft = F.mse_loss((clean * s32 + m32) @ h32.T, b[idx])
        loss = flow + 20.0 * soft
        geom = flow.new_zeros(())
        if gw:
            z, _ = src.d.project_standardized(clean, y[idx], q, r, hw)
            geom = (((z * scale + m - c[idx]) ** 2).sum(1) / e[idx]).mean()
            loss = loss + gw * geom
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        return torch.stack(
            [
                flow.detach().double(),
                soft.detach().double(),
                geom.detach().double(),
                norm.double(),
            ]
        )

    print("Starting", seed, name, steps, initial, flush=True)
    start = time.monotonic()
    graph = None
    for step in range(steps):
        idx.copy_(idxs[step])
        noise.normal_(generator=dev)
        t.uniform_(generator=dev)
        if step < 5 or os.getenv("NO_GRAPH"):
            opt.zero_grad(set_to_none=True)
            vals = backward()
        else:
            if graph is None:
                # Recording queues ops without applying the gradients. Replay once for this batch.
                opt.zero_grad(set_to_none=True)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    vals = backward()
            graph.replay()
        opt.step()
        sched.step()
        if step in (0, 5, 99) or (step + 1) % 2500 == 0:
            v = vals.cpu().numpy()
            assert np.isfinite(v).all()
            print(
                name,
                step + 1,
                tuple(round(float(u), 8) for u in v),
                round(time.monotonic() - start, 2),
                flush=True,
            )
    assert all(torch.isfinite(p).all().item() for p in net.parameters())
    ck = dict(
        model=net.state_dict(),
        seed=seed,
        name=name,
        steps=steps,
        batch=128,
        mean=mean,
        std=std,
        w_scale=w,
        tau=tau,
        soft_weight=20.0,
        geom_weight=gw,
        lr=lr,
        initial=initial,
        final=fingerprint(net),
        elapsed=time.monotonic() - start,
        graph=graph is not None,
    )
    ck.update(meta or {})
    assert ck["initial"] != ck["final"]
    torch.save(ck, out.with_suffix(".tmp"))
    out.with_suffix(".tmp").replace(out)
    print("Saved", out, ck["elapsed"], flush=True)


def main(seed):
    assert seed in (212, 213) and torch.cuda.device_count() == 1
    print(torch.__version__, torch.cuda.get_device_name(), seed)
    work = src.ROOT / str(seed)
    work.mkdir(exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        nn = src.neural(seed, work)
        fit(work, seed, "mlp", "neural", nn)
        bs = src.spline()
        sp = tuple(bs[k] for k in ("H_pca", "C_pca", "b_train", "energy_train"))
        np.savez(
            work / "spline.npz",
            **{k: bs[k] for k in ("Phi_orth", "Psi_orth", "U_pca", "H_pca")},
        )
        fit(work, seed, "mlp", "spline", sp)
        dy, meta = src.darcy()
        for arm in ("soft", "hybrid"):
            fit(work, seed, "darcy", arm, dy, meta)
        fit(work, seed, "sdit", "neural", nn)
        fit(work, seed, "sdit", "spline", sp)
    print("All fits complete", seed)


if __name__ == "__main__":
    main(int(sys.argv[1]))

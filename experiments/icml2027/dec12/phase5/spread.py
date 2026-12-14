"""Change only the magnitude of the stepwise ensemble deviations."""

import json
import sys
from pathlib import Path
import numpy as np
import torch
import h5py

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "phase4"))
import fields as f  # noqa: E402


def center(error):
    mean = error.mean(1, keepdim=True)
    return mean, error - mean


def read_y(start):
    with h5py.File(f.PDE / "burgers.nu0.01.h5", "r") as h:
        return h["tensor"][start : start + 1000].reshape(1000, -1).astype(float)


def intervention(work, ix, decode, provider, gaussian=None):
    cached = gaussian is None
    device = "cpu" if cached else "cuda"

    def make(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64)

    tests = []
    fit = None
    mean_gap = 0
    for start in (8000, 9000):
        y = read_y(start)
        c = provider(start, np.ascontiguousarray(y[:, ix]))
        parts = []
        for lo in range(0, len(y), 8):
            gt = make(y[lo : lo + 8])
            err = decode(make(c[lo : lo + 8])) - gt[:, None]
            mean, dev = center(err)
            deltas = [dev]
            if not cached:
                deltas.append(center(decode(gaussian(start + lo, len(gt))))[1])
            if start == 8000:
                for a in [mean, *deltas]:
                    a[:, :, ix] = 0
                parts.append(
                    torch.stack([f.quadratic(mean, x) for x in deltas], 1).cpu().numpy()
                )
            else:
                assert fit is not None
                cols = []
                gt[:, ix] = 0
                energy = gt.square().sum(1)
                for e in [err] + [mean + a["alpha"] * x for a, x in zip(fit, deltas)]:
                    mean_gap = max(
                        mean_gap, float((e.mean(1, keepdim=True) - mean).abs().max())
                    )
                    anchors = e[:, :, ix].abs().amax(2)
                    e[:, :, ix] = 0
                    cols.append(f.metrics(e, energy, anchors))
                tests.append(torch.stack(cols, 1).cpu().numpy())
        if start == 8000:
            values = np.concatenate(parts)
            fit = [f.fit_scale(values[:, j]) for j in range(values.shape[1])]
            np.save(work / "spread_fit.npy", values)
            (work / "spread_scale.json").write_text(
                json.dumps(fit, indent=2, allow_nan=False)
            )
            print("fixed spread", fit, flush=True)
    z = np.concatenate(tests)
    if cached:
        with np.load(ROOT.parent / "phase4/burgers.npz") as old:
            assert list(old["arms"]) == list(f.ARMS)
            shadow = old["values"][:, f.ARMS.index("centered")]
        z = np.concatenate([z, shadow[:, None]], 1)
    assert z.shape == (1000, 3, len(f.COLS)) and np.isfinite(z).all()
    np.testing.assert_allclose(
        z[:, 1:, 5], np.repeat(z[:, :1, 5], 2, axis=1), rtol=1e-9, atol=1e-12
    )
    assert mean_gap < 1e-10
    np.savez(
        work / "spread.npz",
        values=z,
        arms=["stepwise_qr", "expanded", "centered"],
        columns=f.COLS,
        fields=np.arange(9000, 10000),
        mean_gap=mean_gap,
    )
    print("stepwise, expanded, centered", z.mean(0)[:, :3], mean_gap, flush=True)


@torch.no_grad()
def cached_211():
    torch.set_num_threads(10)
    with np.load(ROOT.parent / "learn/burg.npz") as cache:
        ix = cache["ix"]
        phi, psi, rot, c = [
            torch.as_tensor(cache[k], dtype=torch.float64)
            for k in ("phi", "psi", "rot", "c")
        ]
        assert int(cache["start"]) == 7000

    def decode(z):
        coeff = (z @ rot.T).reshape(len(z), 20, 20, 65)
        return ((psi @ coeff) @ phi.T).flatten(2)

    def provider(start, b):
        return c[start - 7000 : start - 6000]

    intervention(ROOT / "211", ix, decode, provider)
    with (
        np.load(ROOT / "211/h1.npz") as saved,
        np.load(ROOT / "211/spread.npz") as check,
    ):
        np.testing.assert_allclose(
            saved["values"][:, 1, :7], check["values"][:, 0, :7], rtol=1e-7, atol=1e-12
        )


if __name__ == "__main__":
    cached_211()

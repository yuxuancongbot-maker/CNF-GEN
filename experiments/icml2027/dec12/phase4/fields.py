"""CNF prior comparisons, scoring full decoded fields in FP64."""

from pathlib import Path
import json
import sys
import h5py
import numpy as np
from scipy.optimize import minimize_scalar
import torch
from stats4 import paired

from icml_paths import DARCY, PDE, TOOLS

HERE = Path(__file__).resolve().parent
BURG = TOOLS / "burgers-neural-basis-20261201"
ARMS = ("zero", "unit", "scaled", "mean", "centered", "fm")
COLS = (
    "mse",
    "es",
    "rel_es",
    "truth_distance",
    "pair_distance",
    "mean_mse",
    "variance",
    "worst",
    "failures",
)
S = 20


def gpu(x):
    return torch.as_tensor(x, dtype=torch.float64, device="cuda")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def pair_mean(v):
    # Include exact zero diagonal. Work on deviations to avoid cancellation.
    z = v - v.mean(1, keepdim=True)
    gram = z @ z.transpose(1, 2)
    norms = gram.diagonal(dim1=-2, dim2=-1)
    dsq = norms[:, :, None] + norms[:, None, :] - 2 * gram
    dsq.diagonal(dim1=-2, dim2=-1).zero_()
    return dsq.clamp_min(0).sqrt().mean((1, 2))


def quadratic(base, delta):
    return torch.stack(
        [
            base.square().sum(-1).expand_as(delta[:, :, 0]),
            (base * delta).sum(-1),
            delta.square().sum(-1),
            pair_mean(delta)[:, None].expand_as(delta[:, :, 0]),
        ],
        -1,
    )


def fit_scale(p):
    a, b, c, d = np.moveaxis(p, -1, 0)

    def objective(alpha):
        return float(
            np.sqrt(np.maximum(a + 2 * alpha * b + alpha * alpha * c, 0)).mean()
            - alpha * d.mean() / 2
        )

    opt = minimize_scalar(
        objective, bounds=(0.0, 10.0), method="bounded", options={"xatol": 1e-11}
    )
    assert opt.success
    value = min([0.0, 1.0, float(opt.x), 10.0], key=objective)
    return dict(
        alpha=value, train_es=objective(value), es0=objective(0), es1=objective(1)
    )


def metrics(error, energy, anchor):
    sq = error.square().sum(-1)
    truth = sq.sqrt().mean(1)
    pair = pair_mean(error)
    raw = truth - pair / 2
    center = error.mean(1, keepdim=True)
    center_mse = center.square().sum(-1)[:, 0] / energy
    variance = (error - center).square().sum(-1).mean(1) / energy
    mse = sq.mean(1) / energy
    torch.testing.assert_close(center_mse + variance, mse, rtol=1e-10, atol=1e-14)
    return torch.stack(
        [
            mse,
            raw,
            raw / energy.sqrt(),
            truth,
            pair,
            center_mse,
            variance,
            anchor.amax(1),
            (anchor > 1e-6).sum(1),
        ],
        1,
    )


def setup(task):
    if task == "darcy":
        from models_transformer import DarcyFlowTransformer

        ck = load(DARCY / "checkpoints/mlp_basis__trans_fm.pt")
        model = DarcyFlowTransformer(
            dim=289,
            cond_dim=200,
            hidden=256,
            num_heads=4,
            n_layers=4,
            ffn_dim=384,
            n_tokens=17,
        ).cuda()
        model.load_state_dict(ck["model"])
        model.eval()
        ix = np.asarray(ck["constraint_iy"]) * 128 + np.asarray(ck["constraint_ix"])
        p, h, mu, s = [gpu(ck[k]) for k in ("P", "H", "mean", "std")]
        torch.testing.assert_close(h, p[:, ix].T)

        def decode(c):
            return c @ p

        return PDE / "darcy.h5", ix, h, mu, s, decode, model, None
    with np.load(HERE.parent / "learn/burg.npz") as f:
        assert int(f["start"]) == 7000
        phi, psi, rot = [gpu(f[k]) for k in ("phi", "psi", "rot")]
        ix = f["ix"]
        cache = gpu(f["c"][1000:])
    with np.load(BURG / "outputs_v2/burgers_v2_sobolev_pca.npz") as f:
        h = gpu(f["H_pca"])
        assert np.array_equal(ix, (f["t_idx"][:, None] * 1024 + f["x_idx"]).ravel())
    ck = load(BURG / "checkpoints_v3/v3_mlp_hybrid.pt")
    mu, s = [gpu(ck[k]) for k in ("mean", "w_scale")]

    def decode(c):
        z = (c @ rot.T).reshape(*c.shape[:2], 20, 65)
        return ((psi @ z) @ phi.T).flatten(2)

    return PDE / "burgers.nu0.01.h5", ix, h, mu, s, decode, None, cache


def summarize(arr):
    assert np.isfinite(arr).all()
    result = {}
    for i, name in enumerate(ARMS):
        v = arr[:, i]
        row = dict(zip(COLS, v.mean(0).tolist()))
        row["worst"] = float(v[:, -2].max())
        row["failures"] = int(v[:, -1].sum())
        if name != "fm":
            for j in range(3):
                row["fm_minus_" + COLS[j]] = paired(arr[:, -1, j] - v[:, j])
        result[name] = row
    passed = all(not result[k]["failures"] for k in ARMS)
    result["primary"] = passed and all(
        result[k]["fm_minus_es"]["ci"][1] < 0 for k in ("scaled", "mean")
    )
    result["same_mean"] = passed and result["centered"]["fm_minus_es"]["ci"][1] < 0
    return result


@torch.inference_mode()
def main(task):
    path, ix, h, mu, s, decode, model, cache = setup(task)
    print(task, torch.cuda.get_device_name(), h.shape, mu.shape, s.shape, flush=True)
    a = h * s
    q, r = torch.linalg.qr(a.T)

    def project(z, b):
        gap = b - mu @ h.T - z @ a.T
        return z + torch.linalg.solve_triangular(r.T, gap.T, upper=False).T @ q.T

    parts = []
    alpha = gamma = None
    scores = []
    batch = 40 if task == "darcy" else 8
    with h5py.File(path, "r") as f:
        for start in (8000, 9000):
            for lo in range(start, start + 1000, batch):
                if (lo - start) % 200 == 0:
                    print("field", lo, flush=True)
                y = gpu(f["tensor"][lo : lo + batch]).reshape(batch, -1)
                b = y[:, ix]
                noise = torch.stack(
                    [
                        torch.randn(
                            S,
                            len(s),
                            generator=torch.Generator(device="cuda").manual_seed(
                                870000 + j - 7000
                            ),
                            device="cuda",
                        )
                        for j in range(lo, lo + batch)
                    ]
                )
                c0 = mu + s * project(torch.zeros_like(noise[:, 0].double()), b)
                if model is not None:
                    z = noise.flatten(0, 1)
                    obs = b.repeat_interleave(S, 0)
                    for step in range(50):
                        t = torch.full((len(z),), step / 50, device="cuda")
                        z = z + model(z, t, obs.float()) / 50
                        z = project(z.double(), obs).float()
                    cf = (mu + s * project(z.double(), obs)).reshape(batch, S, -1)
                else:
                    cf = cache[lo - 8000 : lo - 8000 + batch]
                eps = noise.double()
                delta = (eps - (eps @ q) @ q.T) * s
                err0 = decode(c0[:, None]) - y[:, None]
                errf = decode(cf) - y[:, None]
                noise_y = decode(delta)
                meanf = errf.mean(1, keepdim=True)
                centered = noise_y - noise_y.mean(1, keepdim=True)
                if start == 8000:
                    for v in (err0, meanf, noise_y, centered):
                        v[:, :, ix] = 0.0
                    parts.append(
                        torch.stack(
                            [quadratic(err0, noise_y), quadratic(meanf, centered)], 1
                        )
                        .cpu()
                        .numpy()
                    )
                else:
                    y[:, ix] = 0.0
                    energy = y.square().sum(-1)
                    cols = []
                    for err in (
                        err0,
                        err0 + noise_y,
                        err0 + alpha * noise_y,
                        meanf,
                        meanf + gamma * centered,
                        errf,
                    ):
                        anchors = err[:, :, ix].abs().amax(2)
                        err[:, :, ix] = 0.0
                        cols.append(metrics(err, energy, anchors))
                    scores.append(torch.stack(cols, 1).cpu().numpy())
            if start == 8000:
                matrix = np.concatenate(parts)
                np.save(task + "_fit.npy", matrix)
                fits = [fit_scale(matrix[:, i]) for i in range(2)]
                alpha, gamma = [fitted["alpha"] for fitted in fits]
                Path(task + "_scales.json").write_text(
                    json.dumps(fits, indent=2, allow_nan=False)
                )
                print("frozen", fits, flush=True)
    arr = np.concatenate(scores)
    assert arr.shape == (1000, len(ARMS), len(COLS))
    np.testing.assert_allclose(arr[:, 3, 0], arr[:, 4, 5], atol=1e-13)
    np.testing.assert_allclose(arr[:, 3, 0], arr[:, -1, 5], atol=1e-13)
    np.savez(
        task + ".npz",
        fields=np.arange(9000, 10000),
        arms=ARMS,
        columns=COLS,
        values=arr,
    )
    result = dict(full=summarize(arr), fit=fits)
    if task == "burgers":
        result.update(first=summarize(arr[:500]), second=summarize(arr[500:]))
    Path(task + ".json").write_text(json.dumps(result, indent=2, allow_nan=False))
    for arm in ARMS:
        print(
            arm, *[result["full"][arm][k] for k in ("mse", "es", "worst", "failures")]
        )
    print(
        task,
        "primary",
        result["full"]["primary"],
        "same mean",
        result["full"]["same_mean"],
        "peak GB",
        torch.cuda.max_memory_allocated() / 1e9,
    )


if __name__ == "__main__":
    assert sys.argv[1] in ("darcy", "burgers")
    main(sys.argv[1])

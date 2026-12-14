"""Executable design for protocol.md."""

import json
from pathlib import Path

import h5py
import numpy as np
import torch

from icml_paths import DARCY, PDE
from models_transformer import DarcyFlowTransformer

HERE = Path(__file__).resolve().parent
CHECKPOINT = DARCY / "checkpoints/mlp_basis__trans_fm.pt"
DATA = PDE / "darcy.h5"

METHODS = ("standard", "matern8", "matern64")
N, DRAWS, CHUNK = 1000, 20, 50
NODES = 128**2
COLUMNS = (
    "pred",
    "null",
    "observed",
    "mse",
    "base",
    "square",
    "cross",
    "far",
    "failures",
    "residual",
    "discrepancy",
)


def gpu(values):
    return torch.as_tensor(values, dtype=torch.float64, device="cuda")


def loads():
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    p, mu, std = (gpu(ck[k]) for k in ("P", "mean", "std"))
    ix = np.asarray(ck["constraint_iy"]) * 128 + np.asarray(ck["constraint_ix"])
    with h5py.File(DATA, "r") as handle:
        y = gpu(handle["tensor"][9000:10000, 0]).reshape(N, NODES)
    with np.load(HERE.parent / "learn/darcy.npz") as cache:
        assert int(cache["start"]) == 6952
        assert np.array_equal(cache["ix"], ix)
        assert torch.equal(gpu(cache["P"]), p)
        a = gpu(cache["c"][9000 - int(cache["start"]) :])
    assert a.shape == (N, DRAWS, 289)
    assert torch.allclose(p[:, ix].T, gpu(ck["H"]))
    return ck, p, mu, std, ix, y, a


def generate_b(ck, p, mu, std, ix, y):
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
    batches = []
    for i in range(0, N, CHUNK):
        noise = []
        for j in range(i, i + CHUNK):
            rng = torch.Generator(device="cuda").manual_seed(1760000 + j)
            noise.append(torch.randn(DRAWS, 289, generator=rng, device="cuda"))
        x = torch.cat(noise)
        cond = y[i : i + CHUNK, ix].float().repeat_interleave(DRAWS, 0)
        for s in range(50):
            x = x + model(x, torch.full((len(x),), s / 50, device="cuda"), cond) / 50
        batches.append((x.double() * std + mu).reshape(CHUNK, DRAWS, 289))
    b = torch.cat(batches)
    h = p[:, ix].T
    q, r = torch.linalg.qr((h * std).T)
    for _ in range(2):
        gap = y[:, None, ix] - b @ h.T
        correction = torch.linalg.solve_triangular(
            r.T, gap.flatten(0, 1).T, upper=False
        )
        b += (correction.T @ q.T * std).reshape_as(b)
    return b


def layout(seed, ix, grid):
    unused = np.setdiff1d(np.arange(NODES), ix)
    rng = np.random.default_rng(seed)
    center = rng.choice(unused)
    if seed <= 2406:
        region = unused[
            (abs(unused // 128 - center // 128) <= 12)
            & (abs(unused % 128 - center % 128) <= 12)
        ]
    else:
        region = unused
    idx = np.r_[ix, rng.choice(region, 25, replace=False)]
    assert np.unique(idx).size == 225
    dist = torch.cdist(grid, grid[idx], compute_mode="donot_use_mm_for_euclid_dist")
    mask = torch.ones(NODES, dtype=torch.bool, device="cuda")
    mask[idx] = False
    far = mask & (dist[:, 200:].amin(1) > 12)
    return idx, mask, far, dist


def increment_map(method, p, std, idx, dist):
    # Rows are sensitivities to the 225 observed values, i.e. the transpose of L.
    if method == "standard":
        q, r = torch.linalg.qr((p[:, idx].T * std).T)
        return torch.linalg.solve_triangular(r, q.T @ (std[:, None] * p), upper=True)
    length = 8 if method == "matern8" else 64
    z = 3**0.5 * dist / length
    kernel = (1 + z) * torch.exp(-z)
    return torch.linalg.solve(kernel[idx], kernel.T)


def predict(a, p, idx, mask, weight):
    # Group A. Center within each field first. No group B samples or targets.
    centered = a - a.mean(1, keepdim=True)
    readout = p[:, mask]
    projected = readout - p[:, idx] @ weight[:, mask]
    factor = 2 / ((DRAWS - 1) * readout.shape[1])
    pred, null = [], []
    for c in centered.split(CHUNK):
        pred.append(factor * (c @ projected).square().sum((1, 2)))
        null.append(factor * (c @ readout).square().sum((1, 2)))
    return torch.cat(pred), torch.cat(null)


def pair_dist(x):
    # Group B. Independent direct pair calculation from a batched Gram matrix.
    gram = x @ x.transpose(1, 2)
    diag = gram.diagonal(dim1=1, dim2=2)
    distances = diag[:, :, None] + diag[:, None, :] - 2 * gram
    i, j = torch.triu_indices(DRAWS, DRAWS, 1, device=x.device)
    return distances[:, i, j].mean(1) / x.shape[-1]


def measure(b, y, p, idx, mask, far, weight):
    rows = []
    for coefs, target in zip(b.split(CHUNK), y.split(CHUNK)):
        before = coefs @ p
        delta = (target[:, None, idx] - before[:, :, idx]) @ weight
        after = before + delta
        res = (after[:, :, idx] - target[:, None, idx]).abs().amax(-1)
        bad = (~torch.isfinite(after).all(-1) | (res > 1e-6)).sum(-1)
        truth = target[:, None, mask]
        den = truth.square().sum((1, 2)) * DRAWS
        final = after[:, :, mask]
        error, change = before[:, :, mask] - truth, delta[:, :, mask]
        mse = (final - truth).square().sum((1, 2)) / den
        base = error.square().sum((1, 2)) / den
        square = change.square().sum((1, 2)) / den
        cross = 2 * (error * change).sum((1, 2)) / den
        remote = delta[:, :, far].square().sum((1, 2)) / (
            DRAWS * target[:, far].square().sum(1)
        )
        discrepancy = (mse - base - square - cross).abs()
        rows.append(
            torch.stack(
                [
                    pair_dist(final),
                    mse,
                    base,
                    square,
                    cross,
                    remote,
                    bad,
                    res.amax(1),
                    discrepancy,
                ],
                dim=1,
            )
        )
    return torch.cat(rows)


def summary(rows):
    result = {name: float(rows[:, i].mean()) for i, name in enumerate(COLUMNS)}
    for name in ("residual", "discrepancy"):
        result[name] = float(rows[:, COLUMNS.index(name)].max())
    result["failures"] = int(rows[:, COLUMNS.index("failures")].sum())
    for key in ("pred", "null"):
        result[key + "_error"] = abs(result[key] / result["observed"] - 1)
    return result


def grouped(data, scores):
    result = {}
    for group, slc in (("local", slice(0, 6)), ("random", slice(6, 12))):
        stats = {}
        for method in METHODS:
            r = summary(data[method][slc].reshape(-1, len(COLUMNS)))
            r["geometry"] = float(np.mean(scores[method][slc]))
            stats[method] = r
        arrays = {k: v[slc].mean(axis=0) for k, v in data.items()}
        contrasts = {k: a[:, 2] - a[:, 0] for k, a in arrays.items()}
        for name in ("mse", "far"):
            j = COLUMNS.index(name)
            contrasts[name] = arrays["matern8"][:, j] - arrays["standard"][:, j]
        rng = np.random.default_rng(2027)
        x = np.stack(list(contrasts.values()), axis=1)
        boot = np.concatenate(
            [x[rng.integers(0, N, (100, N))].mean(1) for _ in range(100)]
        )
        stats["paired"] = {
            k: [
                float(x[:, j].mean()),
                *np.quantile(boot[:, j], [0.025, 0.975]).tolist(),
            ]
            for j, k in enumerate(contrasts)
        }
        stats["geometry_order"] = {
            k: stats["standard"][k] > stats["matern8"][k]
            for k in ("geometry", "far", "mse")
        }
        result[group] = stats
    return result


@torch.inference_mode()
def main():
    assert torch.cuda.device_count() == 1
    print("Device", torch.cuda.get_device_name(), "torch", torch.__version__)
    ck, p, mu, std, ix, y, a = loads()
    b = generate_b(ck, p, mu, std, ix, y)
    initial = [float((x @ p[:, ix] - y[:, None, ix]).abs().max()) for x in (a, b)]
    assert max(initial) < 1e-9 and not torch.equal(a, b)
    print("200-site checks", initial)
    sites = torch.arange(NODES, device="cuda")
    grid = torch.stack([sites // 128, sites % 128], 1).double()
    data = {m: [] for m in METHODS}
    scores = {m: [] for m in METHODS}
    indices, layouts = [], {}
    for seed in range(2401, 2413):
        idx, mask, far, dist = layout(seed, ix, grid)
        indices.append(idx)
        layouts[seed] = {}
        for m in METHODS:
            weight = increment_map(m, p, std, idx, dist)
            geometry = float(weight[200:, far].square().sum() / far.sum())
            pred, null = predict(a, p, idx, mask, weight)
            actual = measure(b, y, p, idx, mask, far, weight)
            rows = torch.column_stack([pred, null, actual]).cpu().numpy()
            data[m].append(rows)
            scores[m].append(geometry)
            record = summary(rows)
            record.update(geometry=geometry, far_sites=int(far.sum()))
            layouts[seed][m] = record
            print(seed, m, record["pred_error"], record["failures"], record["residual"])
    data = {k: np.stack(v) for k, v in data.items()}
    np.savez(
        "per_field.npz",
        **data,
        indices=np.stack(indices),
        columns=COLUMNS,
        seeds=np.arange(2401, 2413),
        fields=np.arange(9000, 10000),
    )
    groups = grouped(data, scores)
    cells = [row[m] for row in groups.values() for m in METHODS]
    checks = {
        "accuracy": all(c["pred_error"] <= 0.05 for c in cells),
        "feasibility": all(c["failures"] == 0 for c in cells),
        "identity": all(c["discrepancy"] <= 1e-9 for c in cells),
        "geometry": all(all(row["geometry_order"].values()) for row in groups.values()),
    }
    payload = dict(initial=initial, layouts=layouts, groups=groups, checks=checks)
    Path("results.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
    print("Complete. Protocol outcomes", checks)


if __name__ == "__main__":
    main()

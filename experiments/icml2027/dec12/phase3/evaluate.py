"""Frozen design for the phase-three checks."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from icml_paths import BASE, DARCY, PDE

HERE = Path(__file__).resolve().parent
LENGTHS = (1, 2, 4, 8, 16, 64)
DRAWS = 20
COLUMNS = ("mse", "far", "near_mse", "far_mse", "es", "max_res", "failures")


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float64)


def grid_setup(task):
    if task == "darcy":
        with np.load(HERE.parent / "learn/darcy.npz") as data:
            ix = data["ix"].copy()
        t, x = np.divmod(np.arange(128**2), 128)
        return ix, t, x, np.column_stack([t, x])
    with np.load(HERE.parent / "learn/burg.npz") as data:
        ix = data["ix"].copy()
    t, x = np.divmod(np.arange(201 * 1024), 1024)
    t, x = 128 * t / 200, 128 * x / 1024
    radius = 128 / (2 * np.pi)
    coords = np.column_stack(
        [t, radius * np.sin(x / radius), radius * np.cos(x / radius)]
    )
    return ix, t, x, coords


def sample_sites(seed, ix, t, x, periodic):
    rng = np.random.default_rng(seed)
    pool = np.setdiff1d(np.arange(len(t)), ix)
    center = rng.choice(pool)
    if seed % 100 <= 6:
        dx = abs(x[pool] - x[center])
        if periodic:
            dx = np.minimum(dx, 128 - dx)
        pool = pool[(abs(t[pool] - t[center]) <= 12) & (dx <= 12)]
    added = rng.choice(pool, size=25, replace=False)
    return np.r_[ix, added]


def distances(x, y):
    return torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist")


def kernel(r, length):
    z = (3**0.5 / length) * r
    return (1 + z) * torch.exp(-z)


def cardinal_weights(dist, idx, length, rhs):
    # Compute just the last 25 columns of the right inverse. The old residual
    # is zero for the requested update. Final residual checks include old sites.
    gram = kernel(dist[idx], length)
    columns = torch.linalg.solve(gram, rhs)
    return torch.cat(
        [kernel(sub, length) @ columns for sub in dist.split(8192)]
    ).T.contiguous()


def make_selections(task, ix, t, x, coords):
    start = 3701 if task == "burgers" else 3601
    grid = gpu(coords)
    rows = []
    matrices = []
    rhs = gpu(np.eye(len(ix) + 25)[:, -25:])
    for seed in range(start, start + 12):
        idx = sample_sites(seed, ix, t, x, task == "burgers")
        dist = distances(grid, grid[idx])
        far = dist[:, -25:].amin(1) > 12
        far[idx] = False
        assert far.any() and np.unique(idx).size == len(idx)
        scores = []
        maps = []
        for length in LENGTHS:
            weight = cardinal_weights(dist, idx, length, rhs)
            scores.append(float(weight[:, far].square().sum() / far.sum()))
            maps.append(weight)
        assert np.isfinite(scores).all()
        winner = int(np.argmin(scores))
        rows.append(
            dict(
                seed=seed,
                added=idx[-25:].tolist(),
                scores=scores,
                chosen=LENGTHS[winner],
                far_sites=int(far.sum()),
            )
        )
        matrices.append((idx, far, maps))
        print("layout", seed, "preselected length", LENGTHS[winner], flush=True)
    # Seal choices before loading any target fields.
    out = dict(lengths=LENGTHS, old=ix.tolist(), layouts=rows)
    Path(f"{task}_choices.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    return matrices, np.array([LENGTHS.index(r["chosen"]) for r in rows])


def coefficient_map(p, std, idx):
    q, r = torch.linalg.qr((p[:, idx].T * std).T)
    rhs = torch.eye(len(idx), dtype=p.dtype, device=p.device)[:, -25:]
    coef = q @ torch.linalg.solve_triangular(r.T, rhs, upper=False)
    return (coef.T * std) @ p


def darcy_inputs(ix):
    from darcy_neural_basis import DarcyFlowModel
    from models_transformer import DarcyFlowTransformer

    with h5py.File(PDE / "darcy.h5", "r") as f:
        y = gpu(f["tensor"][9000:10000, 0]).reshape(1000, -1)
    with np.load(BASE / "mlp_289_pca.npz") as src:
        p = gpu(src["P_pca"])
    specs = [
        (
            "darcy_dit",
            DARCY / "checkpoints/mlp_basis__trans_fm.pt",
            DarcyFlowTransformer(
                dim=289,
                cond_dim=200,
                hidden=256,
                num_heads=4,
                n_layers=4,
                ffn_dim=384,
                n_tokens=17,
            ),
        ),
        (
            "darcy_mlp",
            BASE / "checkpoints/mlp_289_pca_std_cnf_fm.pt",
            DarcyFlowModel(dim=289, cond_dim=200, hidden=512),
        ),
    ]
    for name, path, model in specs:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        model.cuda().eval()
        if "P" in ck:
            assert torch.allclose(p, gpu(ck["P"]), rtol=1e-9, atol=1e-11)
        assert np.array_equal(
            ix, np.asarray(ck["constraint_iy"]) * 128 + np.asarray(ck["constraint_ix"])
        )
        h = p[:, ix].T
        assert torch.allclose(h, gpu(ck["H"]))
        mu, std = gpu(ck["mean"]), gpu(ck["std"])
        q, r = torch.linalg.qr((h * std).T)
        proposals = []
        for i in range(0, len(y), 50):
            x = torch.cat(
                [
                    torch.randn(
                        DRAWS,
                        289,
                        device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(
                            3600000 + j
                        ),
                    )
                    for j in range(i, i + 50)
                ]
            )
            b = y[i : i + 50, ix].float().repeat_interleave(DRAWS, 0)
            for s in range(50):
                x = x + model(x, torch.full((len(x),), s / 50, device="cuda"), b) / 50
            c = (x.double() * std + mu).reshape(50, DRAWS, 289)
            for _ in range(2):
                residual = y[i : i + 50, None, ix] - c @ h.T
                inc = torch.linalg.solve_triangular(
                    r.T, residual.flatten(0, 1).T, upper=False
                )
                c += (inc.T @ q.T * std).reshape_as(c)
            proposals.append(c)
        coeffs = torch.cat(proposals)
        yield name, y, coeffs @ p - y[:, None, :], (p, std), None


def bound_for_layout(psi, ix, added, y):
    # For each repeated spatial site the 20 old times determine the new value.
    lower = np.zeros(len(y))
    overlap = []
    for j in added:
        old = ix[ix % 1024 == j % 1024]
        if len(old):
            assert len(old) == 20
            weights = np.linalg.solve(psi[old // 1024].T, psi[j // 1024])
            gap = y[:, j] - y[:, old] @ weights
            lower = np.maximum(lower, np.abs(gap) / (1 + np.abs(weights).sum()))
            overlap.append(int(j))
    return overlap, lower


def burgers_inputs(ix, matrices):
    with np.load(HERE.parent / "learn/burg.npz") as data:
        assert int(data["start"]) == 7000
        phi, psi, rot = (data[k] for k in ("phi", "psi", "rot"))
        c = gpu(data["c"][2500:3000])
    assert c.shape == (500, 20, 1300)
    with h5py.File(PDE / "burgers.nu0.01.h5", "r") as f:
        ref = f["tensor"][9500:10000].astype(np.float64).reshape(500, -1)
    y = gpu(ref)
    old_times = np.unique(ix // 1024)
    assert len(old_times) == 20 and np.linalg.matrix_rank(psi[old_times]) == 20
    checks, bounds = [], []
    for idx, _, _ in matrices:
        overlap, lower = bound_for_layout(psi, ix, idx[-25:], ref)
        checks.append(
            dict(
                overlap=overlap,
                count=int((lower > 1e-6).sum()),
                worst=float(lower.max()),
            )
        )
        bounds.append(lower)
    np.save("burgers_bounds.npy", np.stack(bounds))
    phi, psi, rot = map(gpu, (phi, psi, rot))
    error = torch.empty((len(y), DRAWS, y.shape[1]), device="cuda", dtype=y.dtype)
    for i in range(0, len(y), 10):
        z = (c[i : i + 10] @ rot.T).reshape(-1, DRAWS, 20, 65)
        error[i : i + 10] = ((psi @ z) @ phi.T).flatten(2) - y[i : i + 10, None, :]
    yield "burgers_mlp", y, error, None, checks


def readouts(error, target, idx, far, weight, chunk):
    columns = []
    for e, y in zip(error.split(chunk), target.split(chunk), strict=True):
        den = y.square().sum(1) - y[:, idx].square().sum(1)
        far_den = y.square() @ far
        if weight is None:
            out = e.clone()
            out[:, :, idx[-25:]] = 0
            changed = torch.zeros_like(den)
        else:
            delta = -(e[:, :, idx[-25:]] @ weight)
            changed = (delta.square() @ far).mean(1) / far_den
            out = e + delta
        res = out[:, :, idx].abs().amax(2)
        out[:, :, idx] = 0
        squared = out.square()
        mse = squared.sum(2).mean(1) / den
        far_mse = (squared @ far).mean(1) / den
        gram = out @ out.transpose(1, 2)
        diag = gram.diagonal(dim1=1, dim2=2)
        d2 = diag[:, :, None] + diag[:, None, :] - 2 * gram
        es = diag.clamp_min(0).sqrt().mean(1) - 0.5 * d2.clamp_min(0).sqrt().mean(
            (1, 2)
        )
        columns.append(
            torch.stack(
                [
                    mse,
                    changed,
                    mse - far_mse,
                    far_mse,
                    es,
                    res.amax(1),
                    (res > 1e-6).sum(1),
                ],
                dim=1,
            )
        )
    result = torch.cat(columns).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite score -- no silent exclusions")
    return result


def bootstrap(values):
    rng = np.random.default_rng(2027)
    draws = np.concatenate(
        [
            values[rng.integers(0, len(values), (100, len(values)))].mean(1)
            for _ in range(100)
        ]
    )
    return [float(values.mean()), *np.quantile(draws, [0.025, 0.975]).tolist()]


def summarize(values, choices, arms, score):
    by_layout = values.mean(2)
    rows = np.arange(len(choices))
    kernel_n = len(LENGTHS)
    kernels = by_layout[:, :kernel_n]
    order = np.argsort(score, axis=1, kind="stable")
    selected = values[rows, choices]
    mse = kernels[:, :, 0]
    excess = mse[rows, choices] / mse.min(1) - 1
    eligible = bool((selected[:, :, 6] == 0).all())
    result = dict(
        choices=[arms[i] for i in choices],
        best=[arms[i] for i in mse.argmin(1)],
        regret=excess.tolist(),
        mean_regret=float(excess.mean()),
        max_regret=float(excess.max()),
        within_one_percent=bool(eligible and (excess <= 0.01).all()),
        eligible=eligible,
        worst_residual=float(values[:, :, :, 5].max()),
        failures=int(values[:, :, :, 6].sum()),
    )
    for k, col in [("mse", 0), ("far", 1), ("raw_es", 4)]:
        ranks = np.argsort(kernels[:, :, col], axis=1, kind="stable")
        hits = int(np.sum(choices == ranks[:, 0]))
        result[k] = dict(
            hits=hits,
            all_order=int((order == ranks).all(1).sum()),
            pair8_64=int(
                (
                    (score[:, 3] < score[:, 5])
                    == (kernels[:, 3, col] < kernels[:, 5, col])
                ).sum()
            ),
        )
    result["H1"] = eligible and result["far"]["hits"] >= 10
    result["H2"] = eligible and result["mse"]["hits"] >= 10
    result["paired_mse"] = {
        arm: bootstrap((selected[:, :, 0] - values[:, i, :, 0]).mean(0))
        for i, arm in enumerate(arms)
    }
    result["adaptive"] = bool(
        eligible
        and np.unique(choices).size > 1
        and all(result["paired_mse"][str(k)][2] < 0 for k in (1, 4, 8))
    )
    for kind, mask in (
        ("overall", slice(None)),
        ("local", slice(0, 6)),
        ("random", slice(6, 12)),
    ):
        result[kind] = {
            arm: dict(
                zip(COLUMNS[:5], by_layout[mask, i, :5].mean(0).tolist(), strict=True)
            )
            for i, arm in enumerate(arms)
        }
    return result


@torch.inference_mode()
def run(task):
    assert torch.cuda.device_count() == 1
    print(task, torch.cuda.get_device_name(), torch.__version__)
    ix, t, x, coords = grid_setup(task)
    matrices, choices = make_selections(task, ix, t, x, coords)
    geometry = json.loads(Path(f"{task}_choices.json").read_text())
    scores = np.array([r["scores"] for r in geometry["layouts"]])
    inputs = darcy_inputs(ix) if task == "darcy" else burgers_inputs(ix, matrices)
    for name, y, error, model, checks in inputs:
        initial = float(error[:, :, ix].abs().max())
        print(name, "initial", initial)
        assert initial < 1e-9
        arms = (
            [str(k) for k in LENGTHS]
            + ["point"]
            + ([] if model is None else ["standard"])
        )
        layouts = []
        for j, (idx, far, maps) in enumerate(matrices):
            extra = [coefficient_map(*model, idx)] if model is not None else []
            vals = []
            far_vector = far.double()
            for m in [*maps, None, *extra]:
                vals.append(
                    readouts(
                        error, y, idx, far_vector, m, 10 if task == "burgers" else 40
                    )
                )
            layouts.append(np.stack(vals))
            print(
                name,
                j + 1,
                "of 12",
                "worst residual",
                float(layouts[-1][:, :, 5].max()),
                flush=True,
            )
        values = np.stack(layouts)
        np.savez(
            f"{name}.npz",
            values=values,
            columns=COLUMNS,
            arms=arms,
            choices=choices,
            fields=np.arange(10000 - len(y), 10000),
            scores=scores,
            old=ix,
            added=np.stack([idx[-25:] for idx, _, _ in matrices]),
        )
        result = summarize(values, choices, arms, scores)
        result.update(name=name, initial=initial, obstructions=checks)
        Path(f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(
            name, "H1", result["H1"], "H2", result["H2"], "failures", result["failures"]
        )
    print("Completed", task, "peak GiB", torch.cuda.max_memory_allocated() / 2**30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("darcy", "burgers"))
    run(parser.parse_args().task)

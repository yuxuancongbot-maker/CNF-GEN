"""Matched inference for both PDEs. One worker per assigned device."""

import json
import sys
import h5py
import numpy as np
import torch

import inputs as src
import fields as f

d = src.d
gpu = f.gpu
SCHEDULES = ("stepwise_qr", "terminal_qr", "eci_m1")
COLS = f.COLS + ("full_mse", "full_rel_es", "solve_max", "solve_failures")
ROOT = src.ROOT


def noise(n, dim, start):
    return torch.stack(
        [
            torch.randn(
                20,
                dim,
                generator=torch.Generator(device="cuda").manual_seed(start + i),
                device="cuda",
            )
            for i in range(n)
        ]
    )


def score(error, target, ix, solve=None):
    res = error[:, :, ix].abs().amax(2)
    solver = res if solve is None else solve
    energy = target.square().sum(1)
    full_sq = error.square().sum(2)
    mse = full_sq.mean(1) / energy
    es = (full_sq.sqrt().mean(1) - f.pair_mean(error) / 2) / energy.sqrt()
    error[:, :, ix] = 0
    off = target.clone()
    off[:, ix] = 0
    rescore = f.metrics(error, off.square().sum(1), res)
    return (
        torch.cat(
            [
                rescore,
                torch.stack([mse, es, solver.amax(1), (solver > 1e-6).sum(1)], 1),
            ],
            1,
        )
        .cpu()
        .numpy()
    )


def record(work, name, values, arms, start=9000):
    arr = np.stack(values, axis=1)
    cols = COLS[: arr.shape[2]]
    assert np.isfinite(arr).all() and len(arms) == arr.shape[1]
    np.savez(
        work / (name + ".npz"),
        values=arr,
        arms=arms,
        columns=cols,
        fields=np.arange(start, start + len(arr)),
    )
    print(name, list(arms), arr[:, :, :3].mean(0).tolist(), flush=True)


def basis_data(work, arm, seed, ref):
    if arm == "neural" and seed == 211:
        return ref
    path = work / ("burgers_v2_sobolev_pca.npz" if arm == "neural" else "spline.npz")
    if arm == "spline" and seed == 211 and not path.exists():
        archive = src.spline()
        np.savez(
            path, **{k: archive[k] for k in ("Phi_orth", "Psi_orth", "U_pca", "H_pca")}
        )
    with np.load(path) as data:
        if arm == "neural":
            for k in ["t_idx", "x_idx"]:
                np.testing.assert_array_equal(data[k], ref[k])
        return {k: data[k] for k in data.files}


def decoder(basis, ix):
    phi, psi, rot, h = [
        gpu(basis[k]) for k in ["Phi_orth", "Psi_orth", "U_pca", "H_pca"]
    ]
    ti, xi = np.divmod(ix, 1024)
    torch.testing.assert_close(
        (psi[ti, :, None] * phi[xi, None, :]).flatten(1) @ rot, h, rtol=1e-9, atol=1e-11
    )

    def decode(c):
        z = (c @ rot.T).reshape(*c.shape[:2], 20, 65)
        return ((psi @ z) @ phi.T).flatten(2)

    return decode


def checkpoint(work, seed, arch, arm):
    if seed != 211:
        ck = f.load(work / f"{arch}_{arm}.pt")
        assert ck["seed"] == seed and ck["name"] == f"{arch}_{arm}"
    elif arch == "mlp":
        ck = f.load(d.V3_MLP_CKPT if arm == "neural" else d.BS_MLP_CKPT)
    elif arm == "spline":
        ck = f.load(d.ATTR_DIR / "burgers/checkpoints/bspline_tau01_small_dit.pt")
    else:
        ck = f.load(d.BURG_DIR / "outputs_v3_small/v3_small_dit_hybrid.pt")
        norm = f.load(d.BURG_DIR / "checkpoints_v3/v3_dit_hybrid.pt")
        ck.update({k: norm[k] for k in ("mean", "w_scale")})
    model = src.network(arch, seed)
    model.load_state_dict(ck["model"])
    return model.eval(), np.asarray(ck["mean"], float), np.asarray(ck["w_scale"], float)


def truth(path, start, n):
    with h5py.File(path, "r") as p:
        return p["tensor"][start : start + n].reshape(n, -1).astype(float)


def draw(params, basis, b, offset, schedule):
    model, mean, scale = params
    d.attr02.SEED_EVAL_OFFSET = offset
    c, _, nfe, sec = d.attr02.sample_with_strategy(
        model,
        schedule,
        mean,
        scale,
        basis["H_pca"],
        b,
        n_test=len(b),
        field_batch=10,
        device="cuda",
    )
    assert nfe == 50 and c.shape == (len(b), 20, 1300)
    return c, sec


def sample(params, basis, decode, ix, y, offset, schedule, predrawn=None):
    c, sec = (
        draw(params, basis, np.ascontiguousarray(y[:, ix]), offset, schedule)
        if predrawn is None
        else predrawn
    )
    rows = []
    for j in range(0, len(y), 8):
        gt = gpu(y[j : j + 8])
        err = decode(gpu(c[j : j + 8])) - gt[:, None]
        rows.append(score(err, gt, ix))
    result = np.concatenate(rows)
    print(
        schedule,
        offset,
        len(y),
        round(sec, 2),
        result[:, 9:11].mean(0),
        result[:, 7].max(),
    )
    return result


def scaled(work, params, basis, decode, ix):
    mu, w = map(gpu, params[1:])
    h = gpu(basis["H_pca"])
    q, r = torch.linalg.qr((h * w).T)
    out = []
    alpha = None
    for start in [8000, 9000]:
        truth_values = truth(d.DATA_PATH, start, 1000)
        rows = []
        for lo in range(0, 1000, 8):
            y = gpu(truth_values[lo : lo + 8])
            eps = noise(len(y), len(w), 870000 + start + lo - 7000).double()
            b = y[:, ix]
            c0 = mu + w * (
                torch.linalg.solve_triangular(r.T, (b - mu @ h.T).T, upper=False).T
                @ q.T
            )
            delta = (eps - (eps @ q) @ q.T) * w
            base = decode(c0[:, None]) - y[:, None]
            dev = decode(delta)
            if start == 8000:
                base[:, :, ix] = 0
                dev[:, :, ix] = 0
                rows.append(f.quadratic(base, dev).cpu().numpy())
            else:
                assert alpha is not None
                out.append(score(base + alpha * dev, y, ix))
        if start == 8000:
            values = np.concatenate(rows)
            fit = f.fit_scale(values)
            np.save(work / "scale_fit.npy", values)
            (work / "scale.json").write_text(json.dumps(fit, indent=2, allow_nan=False))
            alpha = fit["alpha"]
            print("alpha", alpha, flush=True)
    return np.concatenate(out), truth_values


def h1(work, seed, params, basis, decode, ix):
    if seed == 211:
        from shutil import copyfile

        copyfile(ROOT.parent / "review_neon/schedules.npz", work / "h1.npz")
        fit = json.loads((ROOT.parent / "phase4/burgers_scales.json").read_text())[0]
        (work / "scale.json").write_text(json.dumps(fit, indent=2))
        return
    rows, y = scaled(work, params, basis, decode, ix)
    import spread

    saved = []
    w = gpu(params[2])
    q, _ = torch.linalg.qr((gpu(basis["H_pca"]) * w).T)

    def gaussian(start, count):
        z = noise(count, len(w), 870000 + start - 7000).double()
        return (z - (z @ q) @ q.T) * w

    def provider(start, b):
        sampled = draw(params, basis, b, 870000 + start - 7000, "stepwise_qr")
        if start == 9000:
            saved.append(sampled)
        return sampled[0]

    spread.intervention(work, ix, decode, provider, gaussian)
    results = [rows] + [
        sample(
            params,
            basis,
            decode,
            ix,
            y,
            872000,
            method,
            saved[0] if method == "stepwise_qr" else None,
        )
        for method in SCHEDULES
    ]
    with np.load(work / "spread.npz") as z:
        np.testing.assert_allclose(
            z["values"][:, 0], results[1][:, :9], rtol=1e-8, atol=1e-12
        )
    record(work, "h1", results, ("scaled",) + SCHEDULES)


def burgers(work, seed, arch):
    ref = d.load_basis_v3()
    ix = (ref["t_idx"][:, None] * 1024 + ref["x_idx"]).ravel()
    arms = []
    values = []
    for arm in ("neural", "spline"):
        params = checkpoint(work, seed, arch, arm)
        basis = basis_data(work, arm, seed, ref)
        decode = decoder(basis, ix)
        if arch == "mlp" and arm == "neural":
            h1(work, seed, params, basis, decode, ix)
        y = truth(d.DATA_PATH, 9000, 500)
        for method in SCHEDULES if arm == "neural" else SCHEDULES[:1]:
            arms.append(arm + "_" + method)
            values.append(sample(params, basis, decode, ix, y, 3, method))
    record(work, arch, values, arms)


def darcy(work, seed):
    y = truth(src.DPATH, 9000, 1000)
    base = src.SUITE / "checkpoints"
    if seed == 211:
        paths = dict(
            soft=base / "mlp_dit_soft_only_s211.pt",
            hybrid=src.DARCY / "checkpoints/mlp_basis__trans_fm.pt",
        )
    else:
        paths = dict(
            soft=work / "darcy_soft.pt",
            hybrid=work / "darcy_hybrid.pt",
            archive=base / f"mlp_dit_hybrid_s{seed}.pt",
        )
    results = []
    common = None
    for name, path in paths.items():
        model = src.network("darcy", seed)
        ck = f.load(path)
        model.load_state_dict(ck["model"])
        model.eval()
        ix = np.asarray(ck["constraint_iy"]) * 128 + np.asarray(ck["constraint_ix"])
        p, h, m, w = [np.asarray(ck[k], float) for k in ["P", "H", "mean", "std"]]
        np.testing.assert_allclose(p[:, ix].T, h, atol=1e-12)
        if common is None:
            common = ix, p, m, w
        else:
            for a, b in zip(common, (ix, p, m, w)):
                np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-8)
        P, H, mu, std = map(gpu, (p, h, m, w))
        hw = H * std
        q, r = torch.linalg.qr(hw.T)
        rows = []
        for start in range(0, len(y), 50):
            gt = y[start : start + 50]
            b = gt[:, ix]
            cond = gpu(b).repeat_interleave(20, 0)
            residual = gpu(b - (h @ m)[None]).repeat_interleave(20, 0)
            x = noise(len(b), 289, 123 + start).flatten(0, 1)
            for i in range(50):
                x = (
                    x
                    + model(
                        x, torch.full((len(x),), i / 50, device="cuda"), cond.float()
                    )
                    / 50
                )
                z, _ = d.project_standardized(x, residual, q, r, hw)
                x = z.float()
            z, _ = d.project_standardized(x, residual, q, r, hw)
            solve = ((z * std + mu) @ H.T - cond).abs().amax(1).reshape(len(b), 20)
            response = ((z.float() * std.float() + mu.float()).double() @ P).reshape(
                len(b), 20, -1
            )
            target = gpu(gt)
            rows.append(score(response - target[:, None], target, ix, solve))
        results.append(np.concatenate(rows))
        print(name, results[-1].mean(0)[:3])
    record(work, "darcy", results, list(paths))


@torch.no_grad()
def main(seed):
    assert torch.cuda.device_count() == 1
    work = ROOT / str(seed)
    work.mkdir(exist_ok=True)
    print(torch.cuda.get_device_name(), seed)
    for group, end in [
        ("mlp", "mlp_spline"),
        ("darcy", "darcy_hybrid"),
        ("sdit", "sdit_spline"),
    ]:
        if (work / (group + ".npz")).exists():
            continue
        if seed != 211 and not (work / (end + ".pt")).is_file():
            raise FileNotFoundError(f"Run train.py {seed} before evaluating {group}")
        print("begin", group)
        if group == "darcy":
            darcy(work, seed)
        else:
            burgers(work, seed, group)
    print("Completed", seed)


if __name__ == "__main__":
    main(int(sys.argv[1]))

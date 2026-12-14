"""Fill the missing three energy scores on Table 3, with MSE replay checks."""

import json
import numpy as np
import torch
import inputs as src
from evaluate import noise, truth, score, record, gpu, f
from darcy_neural_basis import DarcyFlowModel, project_standardized

BASIS_NAMES = ("fourier_289", "pod_289", "mlp_289_pca")


@torch.no_grad()
def main():
    y = truth(src.DPATH, 9000, 1000)
    results = []
    checks = {}
    for name in BASIS_NAMES:
        ck = f.load(src.BASE / "checkpoints" / f"{name}_std_cnf_fm.pt")
        with np.load(src.BASE / f"{name}.npz") as data:
            key = "P_pca" if name == "mlp_289_pca" else "P"
            p = np.ascontiguousarray(data[key], dtype=np.float64)
        ix = np.asarray(ck["constraint_iy"]) * 128 + np.asarray(ck["constraint_ix"])
        model = DarcyFlowModel(dim=int(ck["N_BASIS"]), cond_dim=int(ck["cond_dim"]),
                               hidden=int(ck["hidden"])).cuda()
        model.load_state_dict(ck["model"])
        model.eval()
        mean, std = np.asarray(ck["mean"], dtype=np.float64), np.asarray(ck["std"], dtype=np.float64)
        h = p[:, ix].T
        hw = gpu(np.ascontiguousarray(h * std[None, :]))
        q, r = torch.linalg.qr(hw.T.contiguous())
        mean_t, std_t, h_t = gpu(mean), gpu(std), gpu(np.ascontiguousarray(h))
        rows = []
        for j in range(0, 1000, 50):
            gt = y[j : j + 50]
            b = gt[:, ix]
            rhs = gpu(b - (h @ mean)[None]).repeat_interleave(20, 0)
            cond = gpu(b).float().repeat_interleave(20, 0)
            x = noise(50, 289, 123 + j).flatten(0, 1)

            def project(x):
                return project_standardized(x, rhs, q, r, hw)[0]

            for step in range(50):
                t = torch.full((len(x),), step / 50, device="cuda")
                x = project(x + model(x, t, cond) / 50).float()
            z = project(x)
            solve = (
                ((z * std_t + mean_t) @ h_t.T - cond.double())
                .abs()
                .amax(1)
                .reshape(50, 20)
            )
            c = (z.float() * std_t.float() + mean_t.float()).double()
            t = gpu(gt)
            rows.append(
                score((c @ gpu(p)).reshape(50, 20, -1) - t[:, None], t, ix, solve)
            )
        arr = np.concatenate(rows)
        with np.load(src.BASE / "outputs/per_field_metrics.npz") as orig:
            old = orig[f"{name}__std_proj__unobs_rel_mse"]
        m = arr[:, 0]
        checks[name] = dict(
            historical=float(old.mean()),
            replay=float(m.mean()),
            max_abs_diff=float(abs(m - old).max()),
            relative_change=float(m.mean() / old.mean() - 1),
            es=float(arr[:, 1].mean()),
            rel_es=float(arr[:, 2].mean()),
            solve_max=float(arr[:, 11].max()),
            converted_max=float(arr[:, 7].max()),
            failures=int(arr[:, 8].sum()),
            solve_failures=int(arr[:, 12].sum()),
        )
        print(name, checks[name], flush=True)
        results.append(arr)
    record(src.ROOT, "table3", results, BASIS_NAMES)
    (src.ROOT / "table3.json").write_text(json.dumps(checks, indent=2, allow_nan=False))
    assert all(
        abs(v["relative_change"]) <= 0.001 and v["solve_failures"] == 0
        for v in checks.values()
    )


if __name__ == "__main__":
    main()

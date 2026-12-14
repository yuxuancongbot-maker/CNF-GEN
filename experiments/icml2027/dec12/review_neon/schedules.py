"""Rescore three existing Burgers schedules on exactly the phase-four fields."""

from pathlib import Path
import sys
import json
import h5py
import numpy as np
import torch

BASE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(BASE / "phase4"), str(BASE / "burgers")]
import fields as f  # noqa: E402
from stats4 import paired  # noqa: E402
import run_burgers_residual_diagnosis as d  # noqa: E402

ARMS = ["scaled", "stepwise_qr", "terminal_qr", "eci_m1"]


def report(x):
    results = {}
    for i, k in enumerate(ARMS):
        z = x[:, i]
        entry = dict(zip(f.COLS, z.mean(axis=0).tolist()))
        entry["worst"] = float(z[:, -2].max())
        entry["failures"] = int(z[:, -1].sum())
        entry["half_pair"] = entry["pair_distance"] / 2
        for j in (0, 1):
            if j != i:
                entry["vs_" + ARMS[j]] = {
                    f.COLS[t]: paired(z[:, t] - x[:, j, t]) for t in (0, 1, 2, 3, 4)
                }
        results[k] = entry
    return results


@torch.no_grad()
def main():
    path, ix, h, _, _, decode, _, cache = f.setup("burgers")
    with np.load(BASE / "phase4/burgers.npz") as saved:
        assert list(saved["arms"]) == list(f.ARMS)
        assert list(saved["columns"]) == list(f.COLS)
        assert np.array_equal(saved["fields"], np.arange(9000, 10000))
        old = saved["values"]
    all_rows = [old[:, 2]]
    with h5py.File(path, "r") as src:
        y = src["tensor"][9000:10000].reshape(1000, -1).astype(float)
    b = np.ascontiguousarray(y[:, ix])
    basis = d.load_basis_v3()
    torch.testing.assert_close(f.gpu(basis["H_pca"]), h)
    d.N_TEST = 1000
    d.attr02.SEED_EVAL_OFFSET = 872000
    model = d.load_mlp_model(d.V3_MLP_CKPT, "cuda")
    print(torch.cuda.get_device_name(), flush=True)
    info = {}
    for arm in ARMS[1:]:
        c, _, nfe, sec = d.evaluate_method_samples(model, basis, b, arm)
        assert nfe == 50 and c.shape == (1000, 20, 1300)
        info[arm] = dict(nfe=nfe, seconds=sec)
        if arm == "stepwise_qr":
            info[arm]["max_coeff_vs_cache"] = float(
                (f.gpu(c) - cache[1000:]).abs().max()
            )
        rows = []
        for i in range(0, len(y), 8):
            gt = f.gpu(y[i : i + 8])
            err = decode(f.gpu(c[i : i + 8])) - gt[:, None]
            res = err[:, :, ix].abs().amax(-1)
            err[:, :, ix] = 0
            gt[:, ix] = 0
            rows.append(f.metrics(err, gt.square().sum(-1), res).cpu().numpy())
        all_rows.append(np.concatenate(rows))
        if arm == "stepwise_qr":
            np.testing.assert_allclose(all_rows[-1], old[:, -1], rtol=1e-6, atol=1e-10)
        print(arm, info[arm], all_rows[-1].mean(0), flush=True)
    arr = np.stack(all_rows, axis=1)
    assert np.isfinite(arr).all()
    np.savez(
        "schedules.npz",
        values=arr,
        arms=ARMS,
        columns=f.COLS,
        fields=np.arange(9000, 10000),
    )
    result = dict(
        details=info,
        overall=report(arr),
        first=report(arr[:500]),
        second=report(arr[500:]),
    )
    Path("schedules.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    for arm in ARMS[1:]:
        print(arm, result["overall"][arm]["vs_scaled"]["es"])
    print("Anchor failures", int(arr[:, :, -1].sum()), "worst", arr[:, :, -2].max())


if __name__ == "__main__":
    main()

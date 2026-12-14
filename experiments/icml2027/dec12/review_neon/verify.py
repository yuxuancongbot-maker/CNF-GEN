"""Check aggregate claims against field rows and phase-four execution flags."""

import json
from pathlib import Path
import numpy as np


def check(values, summary):
    assert len(values) == summary["n"]
    np.testing.assert_allclose(summary["mean"], values.mean())
    rng = np.random.default_rng(2027)
    m = values[rng.integers(len(values), size=(10000, len(values)))].mean(1)
    np.testing.assert_allclose(summary["ci"], np.quantile(m, [0.025, 0.975]))


def schedules():
    j = json.loads(Path("schedules.json").read_text())
    with np.load("schedules.npz") as f:
        a = f["values"]
        names = f["arms"]
        columns = f["columns"]
    with np.load("../phase4/burgers.npz") as old:
        np.testing.assert_allclose(a[:, 0], old["values"][:, 2])
        np.testing.assert_allclose(a[:, 1], old["values"][:, -1], atol=1e-12)
    assert a.shape == (1000, 4, 9) and np.isfinite(a).all()
    np.testing.assert_allclose(a[:, :, 1], a[:, :, 3] - 0.5 * a[:, :, 4])
    np.testing.assert_allclose(a[:, :, 0], a[:, :, 5] + a[:, :, 6])
    assert a[:, :, -1].sum() == 0 and a[:, :, -2].max() <= 1e-6
    for group, arr in [("overall", a), ("first", a[:500]), ("second", a[500:])]:
        for i, arm in enumerate(names):
            data = j[group][arm]
            for c, name in enumerate(columns[:7]):
                np.testing.assert_allclose(data[name], arr[:, i, c].mean())
            for ref in (0, 1):
                if ref != i:
                    check(arr[:, i, 1] - arr[:, ref, 1], data["vs_" + names[ref]]["es"])
    print("Field scores and raw ES paired contrasts passed.")


def motion():
    j = json.loads(Path("screening.json").read_text())
    with np.load("screening.npz") as f:
        a, names, keys, h = [
            f[k] for k in ("outcomes", "arms", "keys", "extra_contact")
        ]
    with np.load("../phase4/motion_summary.npz") as prev:
        np.testing.assert_array_equal(prev["outcomes"][:, :, :, 3, :2], a[:, :, :, :2])
    for i in range(100):
        with np.load(f"../phase4/episodes/{i:03}.npz") as old:
            for k, arm in enumerate(names):
                for z, rows in enumerate(old[arm]):
                    coarse = rows[:, 3] == 0
                    flags = h[i, z, k, : len(rows)]
                    np.testing.assert_array_equal(flags >= 0, coarse)
                    success = (rows[:, 5] == 1) & (rows[:, 6] == 0)
                    np.testing.assert_array_equal(success, rows[:, 7])
                    first = np.flatnonzero(coarse)[:1]
                    fine = np.flatnonzero(flags == 0)[:1]
                    y = a[i, z, k]
                    assert y[7] == success[fine].any()
                    assert y[1] == success[first].any()
                    assert y[0] == success.any()
                    assert y[0] - y[1] == y[2:5].sum()
                    if y[0] and not y[1]:
                        field = 2 if first.size == 0 else 3 if rows[first[0], 6] else 4
                        assert y[field]
                        if field > 2:
                            assert y[field + 2] == flags[first[0]]
    for i, name in enumerate(names):
        assert [j[name][key] for key in keys] == a[:, :, i].sum((0, 1)).tolist()
        check((a[:, :, i, 7] - a[:, :, i, 1]).mean(1), j[name]["dense_minus_original"])
    print("All 200 scenes and 4 arms agree with the frozen execution flags.")


if __name__ == "__main__":
    schedules()
    motion()

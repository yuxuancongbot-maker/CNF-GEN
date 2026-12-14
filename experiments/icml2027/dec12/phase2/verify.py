"""Audit archived numerical outputs against the fixed protocol, without inference."""

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("standard", "matern8", "matern64")


def check_layouts(saved):
    with np.load(HERE.parent / "learn/darcy.npz") as cache:
        primary = cache["ix"]
        assert int(cache["start"]) + 2048 == 9000
    unused = np.setdiff1d(np.arange(128**2), primary)
    for seed, indices in zip(range(2401, 2413), saved, strict=True):
        rng = np.random.default_rng(seed)
        center = rng.choice(unused)
        region = unused
        if seed < 2407:
            offsets = np.stack(
                [unused // 128 - center // 128, unused % 128 - center % 128]
            )
            region = unused[np.max(np.abs(offsets), axis=0) <= 12]
        expected = np.r_[primary, rng.choice(region, size=25, replace=False)]
        np.testing.assert_array_equal(indices, expected)
        assert len(set(indices)) == 225


def check_cell(rows, columns, reference):
    assert np.isfinite(rows).all()
    d = dict(zip(columns, rows.T, strict=True))
    assert np.all(d["residual"] <= 1e-6)
    assert np.all(d["failures"] == 0)
    assert np.all(d["observed"] > 0)
    np.testing.assert_allclose(
        d["mse"] - d["base"], d["cross"] + d["square"], rtol=0, atol=1e-9
    )
    for k, values in d.items():
        if k in ("discrepancy", "residual"):
            stat = values.max()
        elif k == "failures":
            stat = values.sum()
        else:
            stat = values.mean()
        np.testing.assert_allclose(stat, reference[k], rtol=1e-11, atol=1e-20)
    for k in ("pred", "null"):
        actual = d["observed"].mean()
        error = abs(d[k].mean() - actual) / actual
        np.testing.assert_allclose(error, reference[k + "_error"], rtol=1e-10)


def main():
    digest = hashlib.sha256((HERE / "protocol.md").read_bytes()).hexdigest()
    assert digest == (HERE / "frozen.sha256").read_text().split()[0]
    report = json.loads((HERE / "results.json").read_text())
    with np.load(HERE / "per_field.npz") as data:
        check_layouts(data["indices"])
        np.testing.assert_array_equal(data["seeds"], np.arange(2401, 2413))
        np.testing.assert_array_equal(data["fields"], np.arange(9000, 10000))
        columns = list(data["columns"])
        for arm in ARMS:
            rows = data[arm]
            assert rows.shape == (12, 1000, len(columns))
            for key in ("base", "null"):
                i = columns.index(key)
                np.testing.assert_allclose(
                    rows[:, :, i], data["standard"][:, :, i], rtol=1e-10, atol=0
                )
            for seed, values in enumerate(rows, start=2401):
                check_cell(values, columns, report["layouts"][str(seed)][arm])
            for name, group in zip(("local", "random"), np.split(rows, 2), strict=True):
                ref = report["groups"][name][arm]
                check_cell(group.reshape(-1, len(columns)), columns, ref)
                assert ref["pred_error"] <= 0.05
        for row in report["groups"].values():
            assert all(
                row["standard"][k] > row["matern8"][k]
                for k in ("geometry", "far", "mse")
            )
    print(
        "Verified protocol digest, 12 layouts, 36 layout-arm reports, 6 group means and 36,000 field records."
    )


if __name__ == "__main__":
    main()

"""Read-only consistency review of the OpenCode outputs."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LENGTHS = (1, 2, 4, 8, 16, 64)


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def check_layouts(task):
    manifest = load(task + "_choices")
    first, nt, nx = (3601, 128, 128) if task == "darcy" else (3701, 201, 1024)
    old = np.array(manifest["old"])
    rows = manifest["layouts"]
    assert len(rows) == 12
    assert len(set(old)) == len(old) == (200 if task == "darcy" else 1000)
    universe = np.setdiff1d(np.arange(nx * nt), old)
    for k, row in enumerate(rows):
        seed = first + k
        assert row["seed"] == seed and row["far_sites"] > 0
        assert row["chosen"] == LENGTHS[int(np.argmin(row["scores"]))]
        rng = np.random.default_rng(seed)
        center = rng.choice(universe)
        pool = universe
        if k < 6:
            dx = abs(pool % nx - center % nx)
            dt = abs(pool // nx - center // nx)
            if task == "burgers":
                dx = np.minimum(dx, nx - dx) / 8
                dt = dt * 128 / 200
            pool = pool[(dx <= 12) & (dt <= 12)]
        np.testing.assert_array_equal(rng.choice(pool, 25, replace=False), row["added"])
    return manifest


def paired_interval(x):
    generator = np.random.default_rng(2027)
    means = []
    for _ in range(40):
        means.extend(generator.choice(x, (250, len(x)), replace=True).mean(axis=1))
    return [x.mean(), *np.percentile(means, [2.5, 97.5])]


def check_source(source):
    task = source.split("_")[0]
    manifest = check_layouts(task)
    report = load(source)
    n = 500 if task == "burgers" else 1000
    with np.load(ROOT / f"{source}.npz") as f:
        arms = list(f["arms"])
        values = f["values"]
        old, extra, chosen = f["old"], f["added"], f["choices"]
        np.testing.assert_array_equal(f["fields"], np.arange(10000 - n, 10000))
        np.testing.assert_array_equal(old, manifest["old"])
        np.testing.assert_array_equal(
            extra, [row["added"] for row in manifest["layouts"]]
        )
        np.testing.assert_array_equal(
            f["scores"], [row["scores"] for row in manifest["layouts"]]
        )
        np.testing.assert_array_equal(chosen, np.argmin(f["scores"], axis=1))
    assert arms[:7] == [str(k) for k in LENGTHS] + ["point"]
    assert values.shape == (12, len(arms), n, 7)
    assert np.isfinite(values).all()
    assert np.all(values[:, :, :, 1] >= 0)
    np.testing.assert_array_equal(values[:, 6, :, 1], 0.0)
    np.testing.assert_allclose(
        values[:, :, :, 0], values[:, :, :, 2] + values[:, :, :, 3], rtol=1e-12
    )
    assert values[:, :, :, 6].sum() == report["failures"]
    assert values[:, :, :, 5].max() == report["worst_residual"]
    assert np.all((values[:, :, :, 5] > 1e-6) == (values[:, :, :, 6] > 0))
    agg = values.mean(axis=2)
    picks = np.arange(12), chosen
    for name, idx in [("mse", 0), ("far", 1), ("raw_es", 4)]:
        best = agg[:, :6, idx].min(1)
        exact = int((agg[picks][:, idx] == best).sum())
        assert report[name]["hits"] == exact
        if idx == 0:
            np.testing.assert_allclose(agg[picks][:, idx] / best - 1, report["regret"])
            np.testing.assert_array_equal(
                [arms[k] for k in agg[:, :6, idx].argmin(1)], report["best"]
            )
    for i, arm in enumerate(arms):
        ref = (values[picks][:, :, 0] - values[:, i, :, 0]).mean(axis=0)
        np.testing.assert_allclose(
            paired_interval(ref), report["paired_mse"][arm], atol=1e-15
        )
        for label, ix in (
            ("overall", slice(None)),
            ("local", slice(6)),
            ("random", slice(6, 12)),
        ):
            rec = report[label][arm]
            np.testing.assert_allclose(
                agg[ix, i, :5].mean(0),
                [rec[k] for k in ("mse", "far", "near_mse", "far_mse", "es")],
            )
    if task == "burgers":
        bounds = np.load(ROOT / "burgers_bounds.npy")
        assert bounds.shape == (12, n)
        for i, row in enumerate(report["obstructions"]):
            repeated = [j for j in extra[i] if j % 1024 in set(old % 1024)]
            assert repeated == row["overlap"]
            assert int((bounds[i] > 1e-6).sum()) == row["count"]
            assert bounds[i].max() == row["worst"]
        print(
            "Burgers incompatibility bound above tolerance",
            int((bounds > 1e-6).sum()),
            "of",
            bounds.size,
        )
    print(source, "verified", np.prod(values.shape[:3]), "field-arm-layout records")
    return int(np.prod(values.shape[:3]))


if __name__ == "__main__":
    digest = hashlib.sha256((ROOT / "protocol.md").read_bytes()).hexdigest()
    assert digest == (ROOT / "frozen.sha256").read_text().split()[0]
    sources = ["darcy_dit", "darcy_mlp", "burgers_mlp"]
    assert sum(check_source(s) for s in sources) == 12 * (2 * 1000 * 8 + 500 * 7)
    print("All checks passed.")

"""Independent read-only checks against the arrays, seed logs and older records."""

from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
L = np.array([1, 2, 4, 8, 16, 64])
sys.path.insert(0, str(ROOT.parent / "phase4"))
from stats4 import paired  # noqa: E402


def read(path):
    return json.loads((ROOT / path).read_text())


def cv_checks(task):
    meta = read(task + "_cv.json")
    fixed = read(task + "_choices.json")
    actual = read(task + "_observed.json")
    for key, suffix in [("train_lock", "choices"), ("observed_lock", "observed")]:
        assert (
            hashlib.sha256(
                (ROOT / (task + "_" + suffix + ".json")).read_bytes()
            ).hexdigest()
            == meta[key]
        )
    with np.load(ROOT / (task + "_cv.npz")) as raw:
        for name in raw:
            assert np.isfinite(raw[name]).all()
        np.testing.assert_array_equal(raw["added"], fixed["added"])
        for a in raw["added"]:
            assert len(set(a)) == 25 and not set(fixed["old"]).intersection(a)
        cal = raw["train"]
        targets = raw["test"]
        assert cal.shape == targets.shape == (1000, 12, 6)
        assert np.all(targets >= 0) and np.all(cal >= 0)
        zero = np.zeros((1000, 12), dtype=int)
        rules = {
            "geometry": zero + raw["geometry"].argmin(1),
            "dense": zero + cal.mean(0).argmin(1),
            "pooled": zero + cal.mean((0, 1)).argmin(),
            "sparse": zero + raw["train_cv"].mean(0).argmin(1),
            "individual": raw["test_cv"].argmin(2),
        }
    selections = {}
    oracle = targets.mean(0).min(1)
    for name, pick in rules.items():
        np.testing.assert_array_equal(
            L[pick] if name == "individual" else L[pick[0]],
            actual if name == "individual" else fixed["rules"][name],
        )
        vals = targets[np.arange(1000)[:, None], np.arange(12)[None, :], pick]
        selections[name] = vals
        entry = meta["methods"][name]
        np.testing.assert_allclose(vals.mean(0), entry["layout_mse"])
        excess = (vals.mean(0) / oracle - 1) * 100
        np.testing.assert_allclose(
            [excess.mean(), excess.max()],
            [entry["mean_excess"], entry["max_excess"]],
            atol=1e-10,
        )
        assert int((excess <= 1e-10).sum()) == entry["hits"]
    for ref in ("geometry", "pooled"):
        check = paired((selections["dense"] - selections[ref]).mean(1))
        np.testing.assert_allclose(
            check["ci"], meta["methods"]["dense"]["vs"][ref]["ci"]
        )
    checks = meta["train_checks"] + meta["test_checks"]
    assert sum(v["count"] for v in checks) == 2880000
    assert all(
        v["failures"] == 0 and v["worst"] <= 1e-6 and v["direct_error"] <= 1e-10
        for v in checks
    )
    print(task, "decisions, finite scores, reference and residual checks OK")


def get(seed, group, arm, metric):
    with np.load(ROOT / str(seed) / (group + ".npz")) as z:
        assert np.array_equal(
            z["fields"], 9000 + np.arange(500 if group in ("mlp", "sdit") else 1000)
        )
        return z["values"][
            :, list(z["arms"]).index(arm), list(z["columns"]).index(metric)
        ]


def replay():
    with np.load(ROOT.parent / "darcy/rerun/darcy_per_field.npz") as orig:
        for arm, tag in [("soft", "soft_only"), ("hybrid", "hybrid")]:
            for a, b in [("mse", "unobs_rel_mse"), ("rel_es", "es_unobs_rel")]:
                old = orig[f"mlp_dit_{tag}_s211__std_proj__{b}"]
                new = get(211, "darcy", arm, a)
                np.testing.assert_allclose(new.mean(), old.mean(), rtol=0.0001)
                assert np.corrcoef(new, old)[0, 1] > 0.99999
    for group, expected in [
        ("mlp", [0.008481912512, 0.009181570839]),
        ("sdit", [0.009206506505, 0.009754458675]),
    ]:
        for arm, v in zip(("neural", "spline"), expected):
            np.testing.assert_allclose(
                get(211, group, arm + "_stepwise_qr", "full_mse").mean(), v, rtol=0.0001
            )
    with np.load(ROOT / "table3.npz") as scores:
        for i, name in enumerate(scores["arms"]):
            meta = read("table3.json")[name]
            assert abs(meta["relative_change"]) < 0.001 and meta["solve_max"] < 1e-6
            assert meta["failures"] == 0 and meta["solve_failures"] == 0
            np.testing.assert_allclose(scores["values"][:, i, 2].mean(), meta["rel_es"])
    print("Historical Darcy DiT, MLP, Burgers MLP and small DiT replay OK")


def spread_checks(seed):
    work = ROOT / str(seed)
    coeffs = np.load(work / "spread_fit.npy")
    fits = read(work / "spread_scale.json")
    with np.load(work / "spread.npz") as z:
        assert float(z["mean_gap"]) < 1e-10
        for k, fit in enumerate(fits):
            a, b, c, d = coeffs[:, k].transpose(2, 0, 1)

            def loss(t):
                return (
                    np.sqrt(np.maximum(0, a + 2 * b * t + c * t * t)).mean()
                    - d.mean() * t * 0.5
                )

            np.testing.assert_allclose(loss(fit["alpha"]), fit["train_es"])
            assert (
                fit["train_es"] <= min(loss(t) for t in np.linspace(0, 10, 101)) + 1e-9
            )
        vals = z["values"]
        for k in [1, 2]:
            np.testing.assert_allclose(vals[:, 0, 5], vals[:, k, 5], atol=1e-11)
        alpha = fits[0]["alpha"]
        np.testing.assert_allclose(vals[:, 1, 4], alpha * vals[:, 0, 4], rtol=1e-9)
        np.testing.assert_allclose(vals[:, 1, 6], alpha**2 * vals[:, 0, 6], rtol=1e-9)
        assert vals[:, :, 8].sum() == 0
        np.testing.assert_allclose(
            vals[:, 0, 1], get(seed, "h1", "stepwise_qr", "es"), rtol=1e-7
        )
    print(seed, "scale fit and invariant means OK")


def matches(seed):
    work = ROOT / str(seed)
    meta = read(work / "v2_basis_summary.json")
    assert meta["rank_H"] == 1000
    for k, steps, arms in [
        ("mlp", 40000, ("neural", "spline")),
        ("sdit", 25000, ("neural", "spline")),
        ("darcy", 30000, ("soft", "hybrid")),
    ]:
        init = []
        for arm in arms:
            ck = torch.load(
                work / f"{k}_{arm}.pt", map_location="cpu", weights_only=False
            )
            assert ck["steps"] == steps and ck["seed"] == seed and ck["batch"] == 128
            assert ck["soft_weight"] == 20 and ck["geom_weight"] == {
                "soft": 0,
                "hybrid": 1,
            }.get(arm, 20)
            assert ck["final"] != ck["initial"]
            init.append(ck["initial"])
        assert init[0] == init[1]
    print(seed, "fit counts and initialization OK")


def statistics():
    res = read("results.json")
    for task, key, left, right in [
        ("mlp", "full_mse", "neural_stepwise_qr", "spline_stepwise_qr"),
        ("sdit", "full_mse", "neural_stepwise_qr", "spline_stepwise_qr"),
        ("darcy", "mse", "hybrid", "soft"),
        ("h1", "es", "expanded", "scaled"),
    ]:
        vals = np.array(
            [
                get(s, "spread" if task == "h1" else task, left, key)
                - get(s, task, right, key)
                for s in [211, 212, 213]
            ]
        )
        saved = res[task]["contrasts"][left + "_minus_" + right][key]
        delta = vals.mean(0)
        np.testing.assert_allclose(vals.mean(1), saved["per_seed"])
        np.testing.assert_allclose(saved["ci"], paired(delta)["ci"], rtol=1e-9)
        if task != "h1":
            rng = np.random.default_rng(2027)
            boot = [
                delta[rng.integers(0, len(delta), size=len(delta))].mean()
                for _ in range(10000)
            ]
            np.testing.assert_allclose(
                saved["bonferroni"], np.quantile(boot, [1 / 120, 119 / 120]), rtol=1e-9
            )
        for entry in res[task]["means"].values():
            assert entry["failures"] == entry.get("solve_failures", 0) == 0
    print("paired field and adjusted intervals OK")


if __name__ == "__main__":
    for task in ["darcy", "burgers"]:
        cv_checks(task)
    replay()
    spread_checks(211)
    if "--archive" not in sys.argv:
        for seed in [212, 213]:
            matches(seed)
            spread_checks(seed)
        statistics()

"""Read-only checks. Rebuild score identities, paired intervals and every prefix from saved records."""

import json
from pathlib import Path
import numpy as np
from franka_paths import POSE_DATASET


def read(name):
    return json.loads(Path(name + ".json").read_text())


def check_ci(v, obj):
    np.testing.assert_allclose(obj["mean"], v.mean(), atol=1e-14)
    assert obj["n"] == len(v)
    rng = np.random.default_rng(2027)
    reps = v[rng.integers(len(v), size=(10000, len(v)))].mean(1)
    np.testing.assert_allclose(obj["ci"], np.percentile(reps, [2.5, 97.5]), atol=1e-14)


def field(name):
    j = read(name)
    f = np.load(name + ".npz")
    v = f["values"]
    assert v.shape == (1000, 6, 9) and np.isfinite(v).all()
    assert np.array_equal(f["fields"], np.arange(9000, 10000))
    assert list(f["arms"]) == ["zero", "unit", "scaled", "mean", "centered", "fm"]
    np.testing.assert_allclose(v[:, :, 0], v[:, :, 5] + v[:, :, 6], rtol=1e-10)
    np.testing.assert_allclose(v[:, :, 1], v[:, :, 3] - 0.5 * v[:, :, 4])
    np.testing.assert_allclose(v[:, 3, 0], v[:, 4, 5])
    np.testing.assert_allclose(v[:, 3, 0], v[:, 5, 5])
    assert v[:, :, 7].max() < 1e-6 and v[:, :, 8].max() == 0
    params = np.load(name + "_fit.npy")
    assert params.shape == (1000, 2, 20, 4)
    assert j["fit"] == read(name + "_scales")
    for k, s in enumerate(j["fit"]):
        a, b, c, d = np.moveaxis(params[:, k], -1, 0)
        t = s["alpha"]

        def es(x):
            return (np.sqrt(a + 2 * x * b + x * x * c) - x * d / 2).mean()

        np.testing.assert_allclose(es(t), s["train_es"])
        assert min(es(t - 1e-4), es(t + 1e-4)) >= es(t) - 1e-13
    for section, rows in [("full", v), ("first", v[:500]), ("second", v[500:])]:
        if section not in j:
            assert name == "darcy" and section != "full"
            continue
        for i, arm in enumerate(f["arms"]):
            obj = j[section][arm]
            expected = rows[:, i].mean(0)
            expected[7] = rows[:, i, 7].max()
            expected[8] = rows[:, i, 8].sum()
            np.testing.assert_allclose([obj[c] for c in f["columns"]], expected)
            if arm != "fm":
                check_ci(rows[:, -1, 1] - rows[:, i, 1], obj["fm_minus_es"])
    aux = read("attribution")[name]
    check_ci(v[:, 3, 0] - v[:, 0, 0], aux["mean_minus_zero"])
    norm = v[:, 0, 1] / v[:, 0, 2]
    for k, ix in enumerate(np.array_split(norm.argsort(), 4)):
        np.testing.assert_allclose(
            (v[ix, -1, 1] - v[ix, 2, 1]).mean(), aux["by_norm"][k]["delta_es"]
        )
    print(name, v.shape, "verified")


def motion():
    j = read("franka")
    f = np.load("motion_summary.npz")
    inputs = np.load(POSE_DATASET)
    episode = f["episodes"]
    assert len(np.unique(episode)) == 100
    assert not set(episode).intersection(inputs["episode_train"])
    assert not set(episode).intersection(inputs["episode_val"])
    v = f["outcomes"]
    assert v.shape == (100, 2, 4, 8, 5)
    old, above = [], []
    total = 0
    flags = np.zeros((4, 6))
    for i in range(100):
        with np.load(f"episodes/{i:03}.npz") as d:
            clip = inputs["physics_test_indices"][i]
            assert (
                d["clip"] == clip
                and d["ep"] == inputs["episode_test"][clip] == episode[i]
            )
            z = inputs["p_test"][clip, ::16]
            scenes = json.loads(str(d["scenes"]))
            assert len(scenes) == 2
            old.append(all(s["attempt"] <= 1000 for s in scenes))
            above.append(z[:, 2].min() > 0)
            for s in scenes:
                assert (
                    s["center"][2] >= 0.016
                    and np.linalg.norm(z - s["center"], axis=1).min() >= 0.025 - 1e-7
                )
            for a, arm in enumerate(f["arms"]):
                dist = d[arm + "_dist"]
                np.testing.assert_allclose(dist, dist.T)
                np.testing.assert_allclose(np.diag(dist), 0)
                for scene, x in enumerate(d[arm]):
                    assert np.isfinite(x).all()
                    assert (x[:, 0] == 1).all() and (x[:, 8] >= 2135).all()
                    total += len(x)
                    flags[a] += x[:, [0, 1, 3, 5, 6, 7]].mean(axis=0)
                    success = (x[:, 5] == 1) & (x[:, 6] == 0)
                    assert np.array_equal(success, x[:, 7])
                    times = d["gen"][a] + np.cumsum(x[:, 2] + x[:, 4])
                    for b, lim in enumerate(f["budgets"]):
                        n = (
                            min(len(x), int(lim[1:]))
                            if lim.startswith("k")
                            else int(
                                np.searchsorted(times, float(lim[1:]), side="right")
                            )
                        )
                        select = [k for k in range(n) if not x[k, 3]]
                        passed = bool(select) and success[select[0]]
                        uniq = []
                        for k in range(n):
                            if success[k] and not any(dist[h, k] < 0.01 for h in uniq):
                                uniq.append(k)
                        assert v[i, scene, a, b].tolist() == [
                            success[:n].any(),
                            passed,
                            len(uniq),
                            n,
                            bool(select),
                        ]
    assert total == 6200
    summary = read("sensitivity")
    assert summary["extended_episodes"] == episode[~np.asarray(old)].tolist()
    for a, arm in enumerate(f["arms"]):
        np.testing.assert_allclose(
            flags[a] / 200,
            [
                j[arm][k]
                for k in (
                    "solved",
                    "fallback",
                    "planned_contact",
                    "execution",
                    "contact",
                    "success",
                )
            ],
        )
        for b, lim in enumerate(f["budgets"]):
            row = j[arm][lim]
            np.testing.assert_allclose(
                [row[k] for k in f["measures"]], v[:, :, a, b].mean((0, 1))
            )
        diff = (v[:, :, 2, 3] - v[:, :, a, 3]).mean(1)
        if a != 2:
            for k in range(3):
                check_ci(diff[:, k], j[arm]["k10"]["fm_minus_" + f["measures"][k]])
        for subset, mask in [
            ("above", above),
            ("original", old),
            ("both", np.logical_and(old, above)),
        ]:
            check_ci(diff[mask, 1], summary[subset][arm]["fm_minus_screen"])
    print("Verified", total, "rollouts,", v.shape, "budget results and subsets")


if __name__ == "__main__":
    for task in ("darcy", "burgers"):
        field(task)
    motion()

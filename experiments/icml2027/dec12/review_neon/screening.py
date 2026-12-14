"""Offline geometric screening. The 6,200 execution outcomes remain frozen."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import multiprocessing as mp

import numpy as np

BASE = Path(__file__).resolve().parent.parent / "phase4"
sys.path.insert(0, str(BASE))
import motion as m  # noqa: E402
from stats4 import paired  # noqa: E402

COARSE = np.arange(65) * m.ec.DT
NATIVE = np.arange(int(np.ceil(m.ec.DURATION / 0.002))) * 0.002
P = {}
KEYS = (
    "available",
    "selected_success",
    "no_passing",
    "selected_contact",
    "other_failure",
    "selected_contact_and_dense_hit",
    "other_failure_and_dense_hit",
    "dense_success",
    "dense_changed",
    "dense_pass",
    "original_pass",
    "naive_first_success",
    "selected_contact_total",
    "selected_other_total",
)


def classify(x, dense_hits):
    good = x[:, 7].astype(bool)
    assert np.array_equal(good, (x[:, 5] == 1) & (x[:, 6] == 0))
    passed = (x[:, 0] == 1) & (x[:, 3] == 0)
    available = bool(good.any())
    selected = np.flatnonzero(passed)
    fine = np.flatnonzero(passed & ~dense_hits)
    first = selected[0] if len(selected) else -1
    new = fine[0] if len(fine) else -1
    ok = bool(first >= 0 and good[first])
    gap = available and not ok
    hit = bool(first >= 0 and x[first, 6])
    other = first >= 0 and not hit and not ok
    return np.array(
        [
            available,
            ok,
            gap and first < 0,
            gap and hit,
            gap and other,
            gap and hit and dense_hits[first],
            gap and other and dense_hits[first],
            new >= 0 and good[new],
            first != new,
            new >= 0,
            first >= 0,
            good[0],
            hit,
            other,
        ],
        dtype=np.int64,
    )


def setup():
    with np.load(BASE / "proposals.npz") as f:
        P.update({name: f[name] for name in ("gauss", "fm")})
    P["model"] = m.ec.load_scene()


def touches(w, poses):
    model, barrier, _, _ = w
    d = m.mj.MjData(model)
    for q in poses:
        d.qpos[:7] = q
        m.ORIGINAL(model, d)
        if m.blocked(d, barrier):
            return True
    return False


def spread(controls):
    paths = np.stack([m.ec.spline_value(c, COARSE)[m.ev.EVAL_MASK] for c in controls])
    p = m.ec.fk_full(paths, *P["model"])[0]
    rms = np.sqrt(np.square(p[:, None] - p[None, :]).sum(-1).mean(-1))
    return rms


def episode(i):
    outcome = np.empty((2, 4, len(KEYS)), dtype=int)
    flags = np.full((2, 4, 10), -1, dtype=int)
    distances = np.zeros((4, 2))
    tri = np.triu_indices(10, k=1)
    with np.load(BASE / f"episodes/{i:03d}.npz") as f:
        worlds = [m.make_world(s["center"]) for s in json.loads(str(f["scenes"]))]
        for a, arm in enumerate(m.ARMS):
            controls = f[arm + "_ctrl"]
            x = f[arm]
            if arm != "zero":
                proposal = P["fm" if arm == "velocity" else arm][i]
                mat = spread(controls)
                np.testing.assert_allclose(mat, f[arm + "_dist"], atol=1e-9)
                distances[a] = [spread(proposal)[tri].mean(), mat[tri].mean()]
            for b, w in enumerate(worlds):
                for j, c in enumerate(controls):
                    hit = touches(w, m.ec.spline_value(c, COARSE))
                    assert bool(x[b, j, 3]) == hit, (i, arm, b, j)
                    if not hit:
                        flags[b, a, j] = touches(w, m.ec.spline_value(c, NATIVE))
                outcome[b, a] = classify(x[b], flags[b, a, : len(controls)] > 0)
    return outcome, distances, flags


def main():
    with ProcessPoolExecutor(
        12, mp_context=mp.get_context("fork"), initializer=setup
    ) as pool:
        rows = []
        for i, result in enumerate(pool.map(episode, range(100))):
            rows.append(result)
            if i % 10 == 9:
                print(i + 1, flush=True)
    y, d, h = [np.stack(col) for col in zip(*rows)]
    with np.load(BASE / "motion_summary.npz") as prev:
        assert list(prev["arms"]) == list(m.ARMS)
        np.testing.assert_array_equal(prev["outcomes"][:, :, :, 3, :2], y[:, :, :, :2])
    np.testing.assert_array_equal(
        y[:, :, :, 0] - y[:, :, :, 1], y[:, :, :, 2:5].sum(-1)
    )
    np.savez(
        "screening.npz", outcomes=y, keys=KEYS, arms=m.ARMS, rms=d, extra_contact=h
    )
    out = {}
    for a, arm in enumerate(m.ARMS):
        v = y[:, :, a]
        out[arm] = dict(zip(KEYS, v.sum((0, 1)).tolist()))
        out[arm]["extra_hits"] = int((h[:, :, a] == 1).sum())
        out[arm]["reevaluated"] = int((h[:, :, a] >= 0).sum())
        out[arm]["dense_minus_original"] = paired((v[:, :, 7] - v[:, :, 1]).mean(1))
        out[arm]["proposal_and_plan_mm"] = (d[:, a].mean(0) * 1000).tolist()
        print(arm, out[arm], flush=True)
    Path("screening.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Derive episode subsets for the geometry amendment. No replay or retraining."""

from pathlib import Path
import json
import numpy as np
from franka_paths import POSE_DATASET
from stats4 import paired


def summarize(v, keep):
    rows = v[keep].mean(axis=1)
    out = {"episodes": len(rows)}
    for i, arm in enumerate(["zero", "gauss", "fm", "velocity"]):
        out[arm] = dict(
            oracle=float(rows[:, i, 0].mean()),
            screen=float(rows[:, i, 1].mean()),
            paths=float(rows[:, i, 2].mean()),
            fm_minus_screen=paired(rows[:, 2, 1] - rows[:, i, 1]),
        )
    return out


def main():
    extra = {}
    for task in ("darcy", "burgers"):
        with np.load(task + ".npz") as d:
            a = d["values"]
            assert list(d["arms"]) == [
                "zero",
                "unit",
                "scaled",
                "mean",
                "centered",
                "fm",
            ]
        norm = a[:, 0, 1] / a[:, 0, 2]
        np.testing.assert_allclose(a[:, :, 2], a[:, :, 1] / norm[:, None], rtol=1e-10)
        gap = a[:, -1] - a[:, 2]
        strata = []
        for ix in np.array_split(norm.argsort(), 4):
            strata.append(
                dict(
                    n=len(ix),
                    norm_range=[float(norm[ix].min()), float(norm[ix].max())],
                    delta_es=float(gap[ix, 1].mean()),
                    delta_rel_es=float(gap[ix, 2].mean()),
                )
            )
        extra[task] = dict(
            by_norm=strata,
            mean_minus_zero=paired(a[:, 3, 0] - a[:, 0, 0]),
            delta_truth=paired(gap[:, 3]),
            delta_half_pair=paired(gap[:, 4] / 2),
        )
    Path("attribution.json").write_text(json.dumps(extra, indent=2, allow_nan=False))
    with np.load("motion_summary.npz") as f:
        v = f["outcomes"][:, :, :, 3]
        episodes = f["episodes"]
    path = POSE_DATASET
    with np.load(path) as f:
        heights = f["p_test"][f["physics_test_indices"][:100], ::16, 2]
        assert np.array_equal(
            episodes, f["episode_test"][f["physics_test_indices"][:100]]
        )
    attempts = []
    for i in range(100):
        with np.load(f"episodes/{i:03d}.npz") as d:
            attempts.append([s["attempt"] for s in json.loads(str(d["scenes"]))])
    attempts = np.array(attempts)
    original = (attempts <= 1000).all(1)
    above = (heights > 0).all(1)
    out = dict(
        extended_episodes=episodes[~original].tolist(),
        attempt_max=int(attempts.max()),
        extended_attempts=attempts[~original].tolist(),
        original=summarize(v, original),
        above=summarize(v, above),
        both=summarize(v, original & above),
    )
    Path("sensitivity.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    for key in ["original", "above", "both"]:
        print(key, out[key]["episodes"], out[key]["fm"], flush=True)


if __name__ == "__main__":
    main()

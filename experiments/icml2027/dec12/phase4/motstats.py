"""Independent per-scene oracle and prefix screen success."""

import json
from pathlib import Path
import numpy as np
from stats4 import paired

ARMS = ("zero", "gauss", "fm", "velocity")
K = (1, 2, 5, 10)
TIMES = (0.1, 0.25, 0.5, 1.0)
MEASURES = ("oracle", "screen", "paths", "n_ready", "screened")


def prefix(outcome, passed, dist, n):
    success = np.flatnonzero(outcome[:n])
    planned = np.flatnonzero(passed[:n])
    chosen = []
    for i in success:
        if all(dist[i, j] >= 0.01 for j in chosen):
            chosen.append(i)
    return [
        bool(len(success)),
        bool(len(planned) and outcome[planned[0]]),
        len(chosen),
        n,
        bool(len(planned)),
    ]


def aggregate():
    values = np.zeros((100, 2, 4, 8, 5))
    extras = {}
    eps = []
    for i in range(100):
        with np.load(f"episodes/{i:03d}.npz") as d:
            eps.append(int(d["ep"]))
            for a, arm in enumerate(ARMS):
                rows = d[arm]
                # solved, fallback, projection time, planned contact, screen time,
                # execution pass before contact check, contact, success, tick count
                assert rows.shape == (2, 1 if arm == "zero" else 10, 9)
                x = extras.setdefault(arm, [])
                for scene, r in enumerate(rows):
                    done = d["gen"][a] + np.cumsum(r[:, 2] + r[:, 4])
                    passed = (r[:, 0] == 1) & (r[:, 3] == 0)
                    x.append(
                        [
                            r[:, 0].mean(),
                            r[:, 1].mean(),
                            r[:, 3].mean(),
                            r[:, 5].mean(),
                            r[:, 6].mean(),
                            r[:, 7].mean(),
                            d["gen"][a],
                            done[0],
                            done[-1],
                        ]
                    )
                    for b, n in enumerate(
                        [min(k, len(r)) for k in K]
                        + [int((done <= t).sum()) for t in TIMES]
                    ):
                        values[i, scene, a, b] = prefix(
                            r[:, 7], passed, d[arm + "_dist"], n
                        )
    assert len(set(eps)) == 100
    names = [f"k{k}" for k in K] + [f"t{t}" for t in TIMES]
    np.savez(
        "motion_summary.npz",
        outcomes=values,
        episodes=eps,
        arms=ARMS,
        budgets=names,
        measures=MEASURES,
    )
    means = values.mean(1)
    result = {}
    for a, arm in enumerate(ARMS):
        e = np.array(extras[arm])
        result[arm] = dict(
            zip(
                [
                    "solved",
                    "fallback",
                    "planned_contact",
                    "execution",
                    "contact",
                    "success",
                ],
                e.mean(0)[:6].tolist(),
            )
        )
        result[arm]["median_sec"] = dict(
            zip(["batch", "first", "last"], np.median(e[:, 6:], axis=0).tolist())
        )
        for b, name in enumerate(names):
            result[arm][name] = dict(zip(MEASURES, means[:, a, b].mean(0).tolist()))
            if arm != "fm" and b in (3, 5, 7):
                for j, m in enumerate(MEASURES[:3]):
                    result[arm][name]["fm_minus_" + m] = paired(
                        means[:, 2, b, j] - means[:, a, b, j]
                    )
        if arm != "zero":
            result[arm]["oracle10_minus1"] = paired(
                means[:, a, 3, 0] - means[:, a, 0, 0]
            )
            result[arm]["screen10_minus1"] = paired(
                means[:, a, 3, 1] - means[:, a, 0, 1]
            )
        print(arm, result[arm]["k10"], flush=True)
    result["primary"] = all(
        result[arm]["k10"]["fm_minus_screen"]["ci"][0] > 0 for arm in ("zero", "gauss")
    )
    Path("franka.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("Practical superiority", result["primary"])

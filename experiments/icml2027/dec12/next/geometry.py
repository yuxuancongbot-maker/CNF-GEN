"""Summarize hidden reconstruction error and between-draw distances for 64 chairs."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def ci(x):
    rng = np.random.default_rng(2027)
    n = len(x)
    draws = [x[rng.integers(0, n, (200, n))].mean(axis=1) for _ in range(50)]
    return [float(x.mean()), *np.quantile(np.concatenate(draws), [0.025, 0.975]).tolist()]


def cd(a, b):
    return float(np.mean(cKDTree(a).query(b)[0] ** 2) + np.mean(cKDTree(b).query(a)[0] ** 2))


def load_pair(index):
    pair = []
    for rep in (0, 1):
        with np.load(f"chair_{index}_{rep}.npz") as data:
            pair.append(dict(data))
    a, b = pair
    assert a["oid"] == b["oid"] and a["seed"] != b["seed"]
    return a, b


def summarize():
    rows = []
    timings = []
    folds = 0
    for i in range(64):
        a, b = load_pair(i)
        for draw in (a, b):
            timings.append(json.loads(str(draw["timing"])))
            folds += int(draw["det"] <= 0)
        valid = all(
            draw["residual"] < 1e-11
            and draw["det"] > 0
            and all(len(draw[k]) and np.isfinite(draw[k]).all() for k in ("raw", "warp"))
            for draw in (a, b)
        )
        row = dict(
            i=i,
            valid=valid,
            retry=int(a["retry"]) + int(b["retry"]),
            maxres=float(max(a["residual"], b["residual"])),
            mindet=float(min(a["det"], b["det"])),
        )
        for arm in ("raw", "warp"):
            row[arm + "_pair"] = cd(a[arm], b[arm])
            for metric in ("_gap", "_cd"):
                key = arm + metric
                row[key] = float((a[key] + b[key]) / 2)
        rows.append(row)
    Path("perchair.json").write_text(json.dumps(rows, indent=2))
    out = dict(
        valid=sum(r["valid"] for r in rows),
        retries=sum(r["retry"] for r in rows),
        maxres=max(r["maxres"] for r in rows),
        mindet=min(r["mindet"] for r in rows),
        folds=folds,
    )
    for measure in ("cd", "gap", "pair"):
        selected = [r for r in rows if measure != "pair" or r["valid"]]
        raw = np.array([r["raw_" + measure] for r in selected])
        warp = np.array([r["warp_" + measure] for r in selected])
        out[measure] = dict(
            raw=raw.mean(),
            warp=warp.mean(),
            change=ci(warp - raw),
            ratio=warp.mean() / raw.mean(),
            wins=int((warp < raw).sum()),
        )
    out["median_seconds"] = {k: float(np.median([t[k] for t in timings])) for k in timings[0]}
    print(out)
    Path("geometry.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    return rows


if __name__ == "__main__":
    summarize()

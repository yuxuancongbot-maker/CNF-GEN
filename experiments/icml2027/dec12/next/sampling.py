"""Compare between-draw distances with disjoint subsamples from the same surface."""

import json
from pathlib import Path

import numpy as np

from geometry import cd, ci, load_pair, summarize


def main():
    rng = np.random.default_rng(20261212)
    records = []
    for row in summarize():
        if not row["valid"]:
            continue
        pair = load_pair(row["i"])
        n = min(len(draw[arm]) for draw in pair for arm in ("raw", "warp")) // 2
        record = dict(i=row["i"], n=n)
        for arm in ("raw", "warp"):
            repetitions = []
            for _ in range(8):
                x, y = [d[arm][rng.permutation(len(d[arm]))[: 2 * n]] for d in pair]
                within = (cd(x[:n], x[n:]) + cd(y[:n], y[n:])) / 2
                across = (cd(x[:n], y[:n]) + cd(x[n:], y[n:])) / 2
                repetitions.append((within, across))
            record[arm] = np.mean(repetitions, axis=0).tolist()
        records.append(record)

    result = {"count": len(records)}
    for arm in ("raw", "warp"):
        within, across = np.array([r[arm] for r in records]).T
        result[arm] = dict(
            within=within.mean(),
            across=across.mean(),
            diff=ci(across - within),
            greater=int((across > within).sum()),
        )
    Path("split_perchair.json").write_text(json.dumps(records, indent=2))
    Path("sampling.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()

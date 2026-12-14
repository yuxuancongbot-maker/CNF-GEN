import numpy as np


def paired(d):
    d = np.asarray(d, dtype=float)
    assert d.ndim == 1 and np.isfinite(d).all()
    rng = np.random.default_rng(2027)
    reps = np.concatenate(
        [d[rng.integers(0, len(d), (250, len(d)))].mean(1) for _ in range(40)]
    )
    return dict(
        mean=float(np.mean(d)),
        ci=np.quantile(reps, [0.025, 0.975]).tolist(),
        n=len(d),
        negative=int(sum(d < 0)),
        positive=int(sum(d > 0)),
    )

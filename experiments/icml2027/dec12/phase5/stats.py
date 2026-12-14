"""Average paired outcomes over fits on each field before field resampling."""

from functools import lru_cache
import json
from pathlib import Path
import numpy as np

SEEDS = (211, 212, 213)
ROOT = Path(__file__).resolve().parent
OFF = ("mse", "es", "rel_es", "truth_distance", "pair_distance", "mean_mse", "variance")
METRICS = OFF + ("full_mse", "full_rel_es")
BASE = "neural_stepwise_qr"
SPLINE = "spline_stepwise_qr"
ECI = "neural_eci_m1"
TERM = "neural_terminal_qr"


@lru_cache(None)
def weights(n):
    rng = np.random.default_rng(2027)
    rows = []
    for _ in range(40):
        samples = rng.integers(0, n, (250, n))
        rows.extend([np.bincount(ids, minlength=n) for ids in samples])
    return np.asarray(rows, dtype=float) / n


def arrays(filename):
    with np.load(filename) as a:
        z = a["values"]
        arms = a["arms"].tolist()
        columns = a["columns"].tolist()
        assert np.array_equal(a["fields"], np.arange(len(z)) + 9000)
        assert len(set(arms)) == len(arms) and len(set(columns)) == len(columns)
        assert z.shape == (len(z), len(arms), len(columns)) and np.isfinite(z).all()
        np.testing.assert_allclose(z[:, :, 0], z[:, :, 5] + z[:, :, 6], rtol=1e-9)
        np.testing.assert_allclose(z[:, :, 1], z[:, :, 3] - z[:, :, 4] / 2, rtol=1e-9)
        return {arm: dict(zip(columns, z[:, j].T)) for j, arm in enumerate(arms)}


def load(seed, name):
    obj = arrays(ROOT / str(seed) / (name + ".npz"))
    if name == "h1":
        extra = arrays(ROOT / str(seed) / "spread.npz")
        for k in OFF:
            np.testing.assert_allclose(
                obj["stepwise_qr"][k], extra["stepwise_qr"][k], rtol=1e-7, atol=1e-12
            )
        obj.update({k: extra[k] for k in ("expanded", "centered")})
    if name == "darcy":
        obj["archived_hybrid"] = obj.pop("archive", obj["hybrid"])
    return obj


def changes(a, b, primary=False):
    d = a - b
    means = d.mean(1)
    per_field = d.mean(0)
    boot = weights(len(per_field)) @ per_field
    q = np.quantile(boot, [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3])
    res = dict(
        diff=float(per_field.mean()),
        ci=q[:2].tolist(),
        per_seed=means.tolist(),
        sd=float(means.std(ddof=1)),
        percent=float(d.mean() / b.mean() * 100),
        pct_by_seed=(100 * means / b.mean(1)).tolist(),
        n_negative=int((means < 0).sum()),
        n_positive=int((means > 0).sum()),
        wins_by_field=int((per_field < 0).sum()),
        new_only=float(means[1:].mean()),
        new_only_percent=float(d[1:].mean() / b[1:].mean() * 100),
    )
    if primary:
        res["bonferroni"] = q[2:].tolist()
    return res


def tables(kind, start=0, end=None):
    by_seed = [load(seed, kind) for seed in SEEDS]
    arms = list(by_seed[0])
    assert all(list(v) == arms for v in by_seed)
    metrics = OFF if kind == "h1" else METRICS

    def stack(arm, metric):
        return np.stack([v[arm][metric][start:end] for v in by_seed])

    rows = {}
    for arm in arms:
        out = {}
        for k in metrics:
            means = stack(arm, k).mean(1)
            out[k] = dict(
                mean=float(means.mean()),
                per_seed=means.tolist(),
                sd=float(means.std(ddof=1)),
            )
        out.update(
            worst=float(stack(arm, "worst").max()),
            failures=int(stack(arm, "failures").sum()),
        )
        if kind != "h1":
            out.update(
                solve_max=float(stack(arm, "solve_max").max()),
                solve_failures=int(stack(arm, "solve_failures").sum()),
            )
        rows[arm] = out
    if kind == "h1":
        pairs = (
            [(a, "scaled") for a in arms if a != "scaled"]
            + [(a, "stepwise_qr") for a in ("eci_m1", "terminal_qr", "expanded")]
            + [("expanded", "centered")]
        )
        primary = None
    elif kind == "darcy":
        pairs = [
            ("hybrid", "soft"),
            ("archived_hybrid", "soft"),
            ("hybrid", "archived_hybrid"),
        ]
        primary = "mse"
    else:
        pairs = [(BASE, SPLINE), (TERM, BASE), (ECI, BASE), (ECI, TERM)]
        primary = "full_mse"
    contrasts = {}
    for i, (a, b) in enumerate(pairs):
        contrasts[f"{a}_minus_{b}"] = {
            metric: changes(
                stack(a, metric),
                stack(b, metric),
                primary=(i == 0 and metric == primary),
            )
            for metric in metrics
        }
    return dict(n=stack(arms[0], "mse").shape[1], means=rows, contrasts=contrasts)


def scales():
    out = []
    for seed in SEEDS:
        work = ROOT / str(seed)
        alpha = json.loads((work / "scale.json").read_text())["alpha"]
        scales = json.loads((work / "spread_scale.json").read_text())
        if seed == 211:
            scales.append(
                json.loads((ROOT.parent / "phase4/burgers_scales.json").read_text())[1]
            )
        out.append(
            dict(
                seed=seed,
                scaled=alpha,
                expanded=scales[0]["alpha"],
                centered=scales[1]["alpha"],
            )
        )
    return out


def main():
    res = {k: tables(k) for k in ["mlp", "sdit", "darcy", "h1"]}
    res["h1_first"] = tables("h1", 0, 500)
    res["h1_second"] = tables("h1", 500, 1000)
    res["scales"] = scales()
    res["seeds"] = list(SEEDS)
    (ROOT / "results.json").write_text(json.dumps(res, indent=2, allow_nan=False))
    for kind in ["mlp", "sdit", "darcy", "h1"]:
        for key, values in res[kind]["contrasts"].items():
            metric = dict(darcy="mse", h1="es").get(kind, "full_mse")
            v = values[metric]
            print(
                kind,
                key,
                metric,
                v["diff"],
                v.get("bonferroni", v["ci"]),
                v["pct_by_seed"],
            )
    assert all(
        row["failures"] == row.get("solve_failures", 0) == 0
        for k in ("mlp", "sdit", "darcy", "h1")
        for row in res[k]["means"].values()
    )


if __name__ == "__main__":
    main()

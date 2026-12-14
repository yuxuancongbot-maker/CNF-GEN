"""Train-side masking and on-observation cross-validation for CNF corrections."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
import h5py

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent / "phase3"), str(ROOT.parent / "phase4")]
import evaluate as p3  # noqa: E402
from stats4 import paired  # noqa: E402

L = np.array(p3.LENGTHS)


def fp(x):
    return torch.as_tensor(x, dtype=torch.float64)


def folds(q):
    # Stack columns mapping added-site errors to leave-block-out errors.
    return torch.cat(
        [
            torch.linalg.solve(q[i : i + 5, i : i + 5].T, q[:, i : i + 5].T).T
            for i in range(0, 25, 5)
        ],
        1,
    )


def maps(old, added, coords):
    grid = fp(coords)
    k = len(old)
    all_ix = np.r_[old, added.ravel()]
    anchor = grid[all_ix]
    dist = p3.distances(anchor, anchor)
    rhs = fp(np.eye(k + 25)[:, -25:])
    far = torch.cat(
        [
            p3.distances(chunk, grid[added.ravel()]).reshape(len(chunk), -1, 25).amin(2)
            > 12
            for chunk in grid.split(4096)
        ]
    )
    far[old] = False
    for length in L:
        stacked = fp(torch.zeros(len(all_ix), added.size))
        cross = []
        for j in range(len(added)):
            a = np.r_[np.arange(k), k + j * 25 + np.arange(25)]
            gram = p3.kernel(dist[a][:, a], int(length))
            cols = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
            stacked[a, j * 25 : j * 25 + 25] = cols
            cross.append(folds(cols[-25:]))
        w = torch.cat(
            [
                p3.kernel(p3.distances(chunk, anchor), int(length)) @ stacked
                for chunk in grid.split(4096)
            ]
        )
        w = w.reshape(len(grid), -1, 25)
        g = (w.square().sum(2) * far).sum(0) / far.sum(0)
        print("weights", length, float(g.mean()))
        yield w, torch.stack(cross), g


class Decoder:
    def __init__(self, task, old):
        self.task = task
        with np.load(
            ROOT.parent / "learn" / ("darcy.npz" if task == "darcy" else "burg.npz")
        ) as src:
            assert np.array_equal(old, src["ix"])
            self.c = fp(src["c"][8000 - int(src["start"]) :])
            assert self.c.shape[:2] == (2000, 20)
            if task == "darcy":
                self.p = fp(src["P"])
            else:
                self.phi, self.psi, self.rot = [
                    fp(src[k]) for k in ("phi", "psi", "rot")
                ]

    def decode(self, c):
        if self.task == "darcy":
            return c @ self.p
        z = (c @ self.rot.T).reshape(-1, 20, 65)
        return ((self.psi @ z) @ self.phi.T).flatten(1)

    def project(self, w):
        if self.task == "darcy":
            return self.p @ w
        z = (self.psi.T @ w.T.reshape(-1, 201, 1024)) @ self.phi
        return self.rot.T @ z.flatten(1).T

    def truth(self, start):
        name = "darcy.h5" if self.task == "darcy" else "burgers.nu0.01.h5"
        with h5py.File(p3.PDE / name, "r") as f:
            return fp(f["tensor"][start : start + 1000]).reshape(1000, -1)


def sparse(dec, c, y, added, operators):
    obs = y[:, added]
    if dec.task == "darcy":
        pred = c @ dec.p[:, added.ravel()]
    else:
        ti, xi = np.divmod(added.ravel(), 1024)
        h = dec.rot.T @ (dec.psi[ti, :, None] * dec.phi[xi, None, :]).flatten(1).T
        pred = c @ h
    err = pred.reshape(len(c), 20, -1, 25) - obs[:, None]
    batched = err.flatten(0, 1).transpose(0, 1).contiguous()

    def score(m):
        sq = (batched @ m).square().sum(2).T
        return sq.reshape(len(c), 20, -1).mean(1) / obs.square().sum(2)

    return err, torch.stack([score(op[1]) for op in operators], 2).numpy()


def expanded(base, e, dot, wtw):
    # base[N,J], all terms evaluated over the entire grid. Subtract anchor
    # errors on the corrected draws below, including finite precision terms.
    return base + ((e @ wtw - 2 * dot) * e).sum(-1).T


def evaluate_fields(dec, c, y, old, added, operators, err):
    flat = c.flatten(0, 1)
    esq = []
    old_err = []
    for j, batch in enumerate(flat.split(200)):
        e = dec.decode(batch).reshape(-1, 20, y.size(1)) - y[j * 10 : j * 10 + 10, None]
        torch.testing.assert_close(
            e[:, :, added], err[j * 10 : j * 10 + 10], atol=1e-10, rtol=1e-10
        )
        esq.append(e.square().sum(-1).flatten())
        old_err.append(e[:, :, old].flatten(0, 1))
    base = torch.cat(esq)[:, None]
    orig = torch.cat(old_err)
    den = (y.square().sum(1) - y[:, old].square().sum(1))[:, None] - y[
        :, added
    ].square().sum(2)
    assert den.min() > 0
    ea = err.flatten(0, 1).transpose(0, 1).contiguous()
    scores = []
    checks = []
    for length, (w, _, _) in zip(L, operators):
        wt = w.flatten(1)
        dot = (
            (flat @ dec.project(wt) - (y @ wt).repeat_interleave(20, 0))
            .view(len(flat), -1, 25)
            .transpose(0, 1)
        )
        gram = torch.stack([m.T @ m for m in w.unbind(1)])
        sq = expanded(base, ea, dot, gram)
        anchor = []
        direct = []
        for j, a in enumerate(added):
            idx = np.r_[old, a]
            gaps = torch.cat([orig, ea[j]], 1) - ea[j] @ w[idx, j].T
            sq[:, j] -= gaps.square().sum(1)
            anchor.append(gaps.abs().amax(1))
            full = dec.decode(c[0]) - y[0] - ea[j, :20] @ w[:, j].T
            full[:, idx] = 0
            direct.append(full.square().sum(1).mean() / den[0, j])
        residual = torch.stack(anchor, 1)
        mse = sq.reshape(-1, 20, len(added)).mean(1) / den
        direct = torch.stack(direct)
        torch.testing.assert_close(direct, mse[0], rtol=1e-8, atol=1e-12)
        scores.append(mse.numpy())
        checks.append(
            dict(
                length=int(length),
                worst=float(residual.max()),
                failures=int((residual > 1e-6).sum()),
                count=residual.numel(),
                direct_error=float((direct - mse[0]).abs().max()),
            )
        )
        print(dec.task, length, checks[-1])
    return np.stack(scores, 2), checks


def summary(test, choices):
    avg = test.mean(0)
    oracle = avg.min(1)
    results = {}
    selected = {
        k: np.take_along_axis(test, v[..., None], 2)[:, :, 0]
        for k, v in choices.items()
    }
    for name, value in selected.items():
        regret = 100 * (value.mean(0) / oracle - 1)
        vs = {
            ref: paired((value - selected[ref]).mean(1))
            for ref in ["geometry", "pooled", "fixed4"]
        }
        results[name] = dict(
            mse=float(value.mean()),
            layout_mse=value.mean(0).tolist(),
            counts=np.bincount(choices[name].ravel(), minlength=len(L)).tolist(),
            hits=int(sum(regret <= 1e-10)),
            mean_excess=float(regret.mean()),
            max_excess=float(regret.max()),
            near=bool(regret.max() <= 1 and regret.mean() <= 1),
            vs=vs,
            adaptive=bool(
                np.unique(choices[name]).size > 1
                and max(vs[k]["ci"][1] for k in ["pooled", "fixed4"]) < 0
            ),
        )
    return dict(
        oracle_lengths=L[avg.argmin(1)].tolist(),
        oracle_mean=float(oracle.mean()),
        methods=results,
    )


def save(name, obj):
    p = Path(name)
    p.write_text(json.dumps(obj, allow_nan=False, indent=2))
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(task):
    old, t, x, coords = p3.grid_setup(task)
    seed = 5601 if task == "darcy" else 5701
    added = np.stack(
        [
            p3.sample_sites(i, old, t, x, task == "burgers")[-25:]
            for i in range(seed, seed + 12)
        ]
    )
    assert all(len(np.unique(np.r_[old, a])) == len(old) + 25 for a in added)
    operators = list(maps(old, added, coords))
    geom = torch.stack([m[2] for m in operators], 1).numpy()
    dec = Decoder(task, old)
    train, test = dec.c.chunk(2)
    train_y = dec.truth(8000)
    err, cv = sparse(dec, train, train_y, added, operators)
    cal, cal_checks = evaluate_fields(dec, train, train_y, old, added, operators, err)
    fixed = dict(
        geometry=geom.argmin(1),
        dense=cal.mean(0).argmin(1),
        sparse=cv.mean(0).argmin(1),
        pooled=np.full(12, cal.mean((0, 1)).argmin()),
    )
    for i, length in enumerate(L):
        fixed[f"fixed{length}"] = np.full(12, i)
    digest = save(
        task + "_choices.json",
        dict(
            lengths=L.tolist(),
            old=old.tolist(),
            added=added.tolist(),
            rules={k: L[v].tolist() for k, v in fixed.items()},
        ),
    )
    print(task, "locked", digest)
    del train_y
    test_y = dec.truth(9000)
    err, cv_obs = sparse(dec, test, test_y, added, operators)
    picks = {k: np.broadcast_to(v, (1000, 12)) for k, v in fixed.items()}
    picks["individual"] = cv_obs.argmin(2)
    digest_obs = save(task + "_observed.json", L[picks["individual"]].tolist())
    print(task, "locked sparse-only decisions", digest_obs)
    scores, checks = evaluate_fields(dec, test, test_y, old, added, operators, err)
    np.savez(
        task + "_cv.npz",
        train=cal,
        train_cv=cv,
        test=scores,
        test_cv=cv_obs,
        geometry=geom,
        added=added,
    )
    result = summary(scores, picks)
    result.update(
        train_lock=digest,
        observed_lock=digest_obs,
        train_checks=cal_checks,
        test_checks=checks,
    )
    save(task + "_cv.json", result)
    assert not sum(c["failures"] for c in cal_checks + checks)


if __name__ == "__main__":
    torch.set_num_threads(10)
    with torch.inference_mode():
        for task in ["darcy", "burgers"]:
            main(task)

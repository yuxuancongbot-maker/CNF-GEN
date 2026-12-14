"""Per-field metrics used by the layout transfer and confirmation studies."""

import numpy as np
import torch


def score(p, y, err, tol=1e-6):
    p = p.flatten(2)
    y = y.flatten(1)
    valid = torch.isfinite(p).all(-1) & (err <= tol)
    scale = y.norm(dim=1)
    delta = (p - y[:, None]).norm(dim=2) / scale[:, None]
    dist = torch.cdist(p, p, compute_mode="use_mm_for_euclid_dist") / scale[:, None, None]
    dist.diagonal(dim1=1, dim2=2).zero_()
    pairs = valid[:, :, None] & valid[:, None, :]
    n = valid.sum(1)
    total = dist.masked_fill(~pairs, 0).sum((1, 2))
    div = total / (n * (n - 1)).clamp_min(1)
    div[n < 2] = torch.nan
    es = delta.mean(1) - dist.mean((1, 2)) / 2
    metrics = (valid.double().mean(1), err.max(1).values, delta.square().mean(1), es, div)
    return torch.stack(metrics, 1).cpu().numpy()


def save(name, rows):
    values = np.concatenate(rows)
    np.save(name + ".npy", values)
    print(name, values.shape, np.nanmean(values, 0), "max", values[:, 1].max(), flush=True)

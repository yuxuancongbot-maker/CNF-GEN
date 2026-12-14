"""Independent algebraic variance check against the archived Darcy evaluation."""
from pathlib import Path
import json

import h5py
import numpy as np
import torch

from icml_paths import ARCHIVE as base
ck = torch.load(
    base / ".tools/darcy-transformer-ablation-20261201/checkpoints/mlp_basis__trans_fm.pt",
    map_location="cpu", weights_only=False,
)
summary_path = base / "experiments/icml2027_attribution_20261205/darcy/darcy_attribution_summary.json"
summary = json.loads(summary_path.read_text())["seed211_audited_arms"]
std = np.asarray(ck["std"], dtype=np.float64)
H = np.asarray(ck["H"], dtype=np.float64)
P = np.asarray(ck["P"], dtype=np.float64)
ix = np.asarray(ck["constraint_ix"], dtype=int)
iy = np.asarray(ck["constraint_iy"], dtype=int)
unobserved = np.ones(128**2, dtype=bool)
unobserved[iy * 128 + ix] = False
with h5py.File(base / ".tools/pde-repro-e551b35/datasets/pde/darcy.h5", "r") as data:
    targets = np.asarray(data["tensor"][9000:10000, 0], dtype=np.float64).reshape(1000, -1)
energy = np.sum(targets[:, unobserved] ** 2, axis=1)
A = H * std
Q, R = np.linalg.qr(A.T, mode="reduced")
U = std[:, None] * P[:, unobserved]
U_null = U - Q @ (Q.T @ U)
field_cov_trace = float(np.sum(U_null**2))
var_rel_mse = field_cov_trace * np.mean(1 / energy)
zero = summary["mlp289__zero_prior"]["unobs_rel_mse"]
gauss = summary["mlp289__gauss_post"]["unobs_rel_mse"]
gauss_mean20 = summary["mlp289__gauss_post"]["mean_pred_unobs_rel_mse"]
results = dict(
    n_fields=len(energy),
    formula="E relative draw MSE = relative mean MSE + tr(field conditional covariance) / unobserved target energy",
    n_draws=20,
    anchor_rank=int(np.linalg.matrix_rank(A)),
    nullity=A.shape[1] - np.linalg.matrix_rank(A),
    coef_std_min=std.min(),
    coef_std_max=std.max(),
    covariance_trace_unobserved=field_cov_trace,
    relative_mse_from_covariance=var_rel_mse,
    deterministic_relative_mse=zero,
    analytic_expected_draw_relative_mse=zero + var_rel_mse,
    archived_draw_relative_mse=gauss,
    analytic_expected_mean20_relative_mse=zero + var_rel_mse / 20,
    archived_mean20_relative_mse=gauss_mean20,
    orthogonality_error=float(np.max(np.abs(Q.T @ Q - np.eye(A.shape[0])))),
    residual_null_action=float(np.max(np.abs(A - (A @ Q) @ Q.T))),
    operator_anchor_match=float(np.max(np.abs(H - P[:, iy * 128 + ix].T))),
)
for key, value in results.items():
    if isinstance(value, np.generic):
        results[key] = value.item()
assert results["operator_anchor_match"] < 1e-9
assert results["residual_null_action"] < 1e-9
assert abs(gauss - results["analytic_expected_draw_relative_mse"]) / gauss < 0.02
print(json.dumps(results, indent=2))

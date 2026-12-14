import math
import json
from pathlib import Path

import numpy as np
import torch

import run_burgers_residual_diagnosis as d

def gpu(v):
    return torch.as_tensor(v, device="cuda", dtype=torch.float64)

def dx(v):
    return (v.roll(-1, -1) - v.roll(1, -1)) / (2 * d.DX)

def terms(v):
    middle = v[..., 1:-1, :]
    time = (v[..., 2:, :] - v[..., :-2, :]) / (2 * d.DT_PHYS)
    flux = dx(0.5 * middle.square())
    diffusion = (d.NU / math.pi) * (middle.roll(-1, -1) - 2 * middle + middle.roll(1, -1)) / d.DX**2
    return time, flux, -diffusion

@torch.inference_mode()
def run():
    neural = d.load_basis_v3()
    ti, xi = neural["t_idx"], neural["x_idx"]
    y, b, *_ = d.load_test_fields(500, ti, xi)
    off = d.make_off_anchor_mask(ti, xi)
    print("Building matched adaptive spline basis", flush=True)
    spline = d.attr02.build_adaptive_tensor_bspline_basis(
        ti, xi, lambda P, T: d.project_train_9000(P, T, ti, xi)
    )
    data = {}
    for name, ckpt, basis in [
        ("neural", d.V3_MLP_CKPT, neural),
        ("bspline", d.BS_MLP_CKPT, spline),
    ]:
        print("Sampling", name, flush=True)
        model = d.load_mlp_model(ckpt, "cuda")
        c, fp64, nfe, sec = d.evaluate_method_samples(model, basis, b, "stepwise_qr")
        phi, psi, rot = [gpu(basis[k]) for k in ("Phi_orth", "Psi_orth", "U_pca")]
        src = d.attr02.eval_field_metrics_from_coeffs(
            c, fp64, basis["Phi_orth"], basis["Psi_orth"], basis["U_pca"],
            basis["H_pca"], y, b, off, device="cuda"
        )
        rows = []
        for i in range(0, 500, 4):
            coeff = (gpu(c[i:i+4]) @ rot.T).reshape(-1, d.NSAMP, d.KT, d.NX)
            p = (psi @ coeff) @ phi.T
            gt = gpu(y[i:i+4])[:, None]
            g = terms(gt)
            t = terms(p)
            r2, g2 = sum(t).square(), sum(g).square()
            slope = dx(gt[..., 1:-1, :]).abs().flatten(2)
            top = (slope >= torch.quantile(slope, 0.9, dim=-1, keepdim=True)).reshape(gt.shape[0], 1, *r2.shape[-2:])
            reduced = [
                r2.mean((1, 2, 3)),
                r2[:, :, off[1:-1]].mean((1, 2)),
                g2.mean((1, 2, 3)),
                (r2 * top).sum((1, 2, 3)) / (r2.shape[1] * top.sum((1, 2, 3))),
                (r2 * ~top).sum((1, 2, 3)) / (r2.shape[1] * (~top).sum((1, 2, 3))),
            ]
            reduced.extend((a - z).square().mean((1, 2, 3)) for a, z in zip(t, g))
            rows.extend(torch.stack(reduced, dim=1).cpu().numpy().tolist())
        fields = np.asarray(rows)
        names = ["canonical", "off_anchor", "ground_truth", "top10", "lower90",
                 "time_term_error", "flux_term_error", "diffusive_term_error"]
        result = {k: float(v) for k, v in zip(names, fields.mean(axis=0))}
        result.update(legacy=float(np.mean(src["burg_script"])),
                      full_rel_mse=float(np.mean(src["full_rel_mse"])),
                      anchor_max=float(np.max(fp64)), nfe=nfe, per_field=rows)
        data[name] = result
        print(name, {k: v for k, v in result.items() if k != "per_field"}, flush=True)
    assert abs(data["neural"]["canonical"] - 7.285628) < 2e-5
    assert abs(data["neural"]["ground_truth"] - 0.457293) < 2e-5
    assert abs(data["neural"]["legacy"] - 24.834374) < 0.005
    assert abs(data["bspline"]["legacy"] - 17.26785) < 0.005
    diffs = np.array(data["neural"]["per_field"])[:, 0] - np.array(data["bspline"]["per_field"])[:, 0]
    rng = np.random.default_rng(20261209)
    draws = diffs[rng.integers(0, len(diffs), size=(10000, len(diffs)))].mean(axis=1)
    data["comparison"] = dict(diff=float(diffs.mean()), wins_neural=int((diffs < 0).sum()),
                              ci95=np.quantile(draws, [0.025, 0.975]).tolist(), fields=500,
                              draws_per_field=d.NSAMP, seed=211, ordered_metrics=names)
    out = Path("paired_gpu_review_summary.json")
    out.write_text(json.dumps(data, indent=2) + "\n")
# Redirect all writes to cwd only - already in cwd since we copied scripts here

if __name__ == "__main__":
    run()

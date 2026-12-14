import sys
sys.path.insert(0,'../burgers')
from field_metrics import save, score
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
        phi,psi,rot=[gpu(basis[k]) for k in ("Phi_orth","Psi_orth","U_pca")]
        for schedule in ['terminal_qr','stepwise_qr','zero_prior']:
            c,_,nfe,sec=d.evaluate_method_samples(model,basis,b,schedule)
            print(schedule,nfe,sec)
            rows=[]
            for i in range(0,500,4):
                mat=(gpu(c[i:i+4])@rot.T).reshape(-1,d.NSAMP,d.KT,d.NX)
                p=(psi@mat)@phi.T
                gt=gpu(y[i:i+4])
                err=(p-gt[:,None])[:,:,~off].abs().amax(-1)
                rows.append(score(p[:,:,off],gt[:,off],err))
            save('burg_'+name+'_'+schedule,rows)
run()

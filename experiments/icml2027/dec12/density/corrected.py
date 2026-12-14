"""Darcy CPU density experiment: 1000 cases, m=10,25,50,100,150,200 with 3 random seeds.

Implements algebraic variance check against archived Darcy evaluation.
See ../darcy/rerun/variance_audit.py
for checkpoint and target loading reference.
"""
import json
import numpy as np
import torch
import h5py
from pathlib import Path
from numpy.linalg import matrix_rank, cond, qr, svd

# ── Paths ──────────────────────────────────────────────────────────────────
from icml_paths import ARCHIVE as BASE

# Checkpoint (std, H, P, constraint_ix, constraint_iy, mean)
CK_PATH = BASE / ".tools/darcy-transformer-ablation-20261201/checkpoints/mlp_basis__trans_fm.pt"

# Targets HDF5 (1000 cases, 128×128 grid)
HDF5_PATH = BASE / ".tools/pde-repro-e551b35/datasets/pde/darcy.h5"

# Archived summary for m=200 verification
SUMMARY_PATH = BASE / "experiments/icml2027_attribution_20261205/darcy/darcy_attribution_summary.json"

# Output directory
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load checkpoint ────────────────────────────────────────────────────────
print("Loading checkpoint...")
ck = torch.load(CK_PATH, map_location="cpu", weights_only=False)
std = np.asarray(ck["std"], dtype=np.float64)        # (289,)
H = np.asarray(ck["H"], dtype=np.float64)           # (200, 289)
P = np.asarray(ck["P"], dtype=np.float64)           # (289, 16384)
mean = np.asarray(ck["mean"], dtype=np.float64)     # (289,)
constraint_ix = np.asarray(ck["constraint_ix"], dtype=int)  # (200,)
constraint_iy = np.asarray(ck["constraint_iy"], dtype=int)  # (200,)

print(f"std shape: {std.shape}, H shape: {H.shape}, P shape: {P.shape}")
print(f"mean shape: {mean.shape}")

# ── Load targets ───────────────────────────────────────────────────────────
print("Loading targets...")
with h5py.File(HDF5_PATH, "r") as data:
    targets = np.asarray(data["tensor"][9000:10000, 0], dtype=np.float64).reshape(1000, -1)  # (1000, 16384)
print(f"targets shape: {targets.shape}")
import json
rows=[]
idx=constraint_iy*128+constraint_ix
assert np.unique(idx).size==200
for seed in (211,212,213):
    perm=np.random.RandomState(seed).permutation(200)
    for m in (10,25,50,100,150,200):
        sel=perm[:m]
        mask=np.ones(16384,dtype=bool)
        mask[idx[sel]]=False
        h=H[sel]
        a=h*std
        q,r=np.linalg.qr(a.T,mode="reduced")
        y=targets[:,idx[sel]]-h@mean
        z=np.linalg.solve(r.T,y.T).T@q.T
        z+=np.linalg.solve(r.T,(y-z@a.T).T).T@q.T
        c=z*std+mean
        resid=np.abs(c@h.T-targets[:,idx[sel]]).max(axis=1)
        pred=c@P
        field_resid=np.abs(pred[:,idx[sel]]-targets[:,idx[sel]]).max(axis=1)
        energy=(targets[:,mask]**2).sum(axis=1)
        mse=(((pred-targets)[:,mask])**2).sum(axis=1)/energy
        u=std[:,None]*P[:,mask]
        var=((u-q@(q.T@u))**2).sum()/energy
        rank=int(np.linalg.matrix_rank(a))
        np.savez(f'cases_{seed}_{m}.npz',sel=sel,resid=resid,field_resid=field_resid,mse=mse,var=var)
        row=dict(seed=seed,m=m,rank=rank,free=289-rank,cond=float(np.linalg.cond(a)),resid=float(resid.max()),field_resid=float(field_resid.max()),mse=float(mse.mean()),variance=float(var.mean()))
        rows.append(row)
        print(row,flush=True)
with open('results.json','w') as f:
    json.dump(rows,f,indent=2)
assert all(abs(d['mse']-0.000416709546)<1e-8 and abs(d['variance']-0.012845596)<1e-8 for d in rows if d['m']==200)

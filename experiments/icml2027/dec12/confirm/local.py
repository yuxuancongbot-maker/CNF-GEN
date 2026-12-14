import sys

import numpy as np
import torch

from darcy_proposals import project, sample
from field_metrics import save, score


@torch.inference_mode()
def run():
    y, ix, P, _, std, prior = sample()
    c = project(prior, y, ix, P, std)
    grid=torch.arange(16384,device='cuda')
    xy=torch.stack([grid//128,grid%128],1).double()
    layout = sys.argv[1] if len(sys.argv) > 1 else "local"
    unused=np.setdiff1d(np.arange(16384),ix)
    for seed in range(901,907):
        rng=np.random.default_rng(seed)
        center=rng.choice(unused)
        region=unused[(abs(unused//128-center//128)<=12)&(abs(unused%128-center%128)<=12)]
        idx=np.r_[ix,rng.choice(region if layout=='local' else unused,25,replace=False)]
        np.save(f'idx_{layout}_{seed}.npy',idx)
        mask=np.ones(16384,bool)
        mask[idx]=False
        dist=torch.cdist(xy,xy[idx])
        far=(dist[:,200:].amin(1)>12).cpu().numpy()&mask
        for method in ('base','standard','matern8','matern64','gaussian8'):
            if method=='standard':
                a=P[:,idx].T*std
                qa,ra=torch.linalg.qr(a.T)
                weight=torch.linalg.solve_triangular(ra,qa.T@(std[:,None]*P),upper=True)
            elif method!='base':
                z=3**0.5*dist/(64 if method=='matern64' else 8)
                k=torch.exp(-0.5*(dist/8)**2) if method=='gaussian8' else (1+z)*torch.exp(-z)
                print(method,'cond',torch.linalg.cond(k[idx]).item())
                weight=torch.linalg.solve(k[idx],k.T)
            rows=[]
            for i in range(0,1000,50):
                p=c[i:i+50]@P
                gt=y[i:i+50]
                new=p if method=='base' else p+(gt[:,None,idx]-p[:,:,idx])@weight
                err=(new[:,:,idx]-gt[:,None,idx]).abs().amax(-1)
                res=score(new[:,:,mask],gt[:,mask],err)
                change=((new-p)[:,:,far].square().sum(-1).mean(1)/gt[:,far].square().sum(-1)).cpu().numpy()
                rows.append(np.column_stack([res,change]))
            save(f'{layout}_{seed}_{method}',rows)


if __name__ == "__main__":
    run()

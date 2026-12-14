import numpy as np
import torch

from darcy_proposals import sample
from field_metrics import save, score


@torch.inference_mode()
def run():
    y, ix, P, mu, std, prior = sample()
    unused=np.setdiff1d(np.arange(16384),ix)
    for seed in (211,212,213):
        rng=np.random.default_rng(seed)
        center=rng.choice(unused)
        region=unused[(abs(unused//128-center//128)<=12)&(abs(unused%128-center%128)<=12)]
        for layout,extra in [('random',rng.choice(unused,25,False)),('local',rng.choice(region,25,False))]:
            idx=np.r_[ix,extra]
            mask=np.ones(16384,bool)
            mask[idx]=False
            np.save(f'idx_{layout}_{seed}.npy',idx)
            for mode in ('base','standard','euclidean','mean'):
                sel=ix if mode=='base' else idx
                H=P[:,sel].T
                scale=torch.ones_like(std) if mode=='euclidean' else std
                a=H*scale
                q,r=torch.linalg.qr(a.T)
                print(seed,layout,mode,'rank',torch.linalg.matrix_rank(a).item(),'cond',torch.linalg.cond(a).item())
                c=prior if mode!='mean' else mu.expand_as(prior)
                for _ in range(2):
                    gap=y[:,None,sel]-c@H.T
                    c=c+(torch.linalg.solve_triangular(r.T,gap.flatten(0,1).T,upper=False).T@q.T*scale).reshape_as(c)
                rows=[]
                for i in range(0,1000,50):
                    p=c[i:i+50]@P
                    gt=y[i:i+50]
                    err=(p[:,:,idx]-gt[:,None,idx]).abs().amax(-1)
                    rows.append(score(p[:,:,mask],gt[:,mask],err))
                save(f'dar_{layout}_{seed}_{mode}',rows)


if __name__ == "__main__":
    run()

import numpy as np
import torch

from darcy_proposals import project, sample
from field_metrics import score


@torch.inference_mode()
def run():
    y, ix, P, _, std, prior = sample()
    c = project(prior, y, ix, P, std)
    grid=torch.arange(16384,device='cuda')
    xy=torch.stack([grid//128,grid%128],1).double()
    for layout in ['local','random']:
        for seed in [211,212,213]:
            idx=np.load(f'idx_{layout}_{seed}.npy')
            assert np.array_equal(idx[:200],ix)
            mask=np.ones(16384,bool)
            mask[idx]=False
            dist=torch.cdist(xy,xy[idx])
            far=(dist[:,200:].amin(1)>12).cpu().numpy()&mask
            h=P[:,idx].T
            qa,ra=torch.linalg.qr((h*std).T)
            trial=c
            for _ in range(2):
                gap=y[:,None,idx]-trial@h.T
                trial=trial+(torch.linalg.solve_triangular(ra.T,gap.flatten(0,1).T,upper=False).T@qa.T*std).reshape_as(trial)
            rows,change=[],[]
            for i in range(0,1000,50):
                p=c[i:i+50]@P
                gt=y[i:i+50]
                new=trial[i:i+50]@P
                delta=new-p
                err=(new[:,:,idx]-gt[:,None,idx]).abs().amax(-1)
                rows.append(score(new[:,:,mask],gt[:,mask],err))
                change.append((delta[:,:,far].square().sum(-1).mean(1)/gt[:,far].square().sum(-1)).cpu().numpy())
            ref=np.load(f'dar_{layout}_{seed}_standard.npy')
            assert np.allclose(np.concatenate(rows),ref,rtol=1e-5,atol=1e-9)
            np.save(f'standard_{layout}_{seed}_far.npy',np.concatenate(change))
            print(layout,seed,far.sum(),np.mean(change))


if __name__ == "__main__":
    run()

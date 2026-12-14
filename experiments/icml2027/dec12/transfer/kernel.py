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
    for layout in ['local','random']:
        for seed in [211,212,213]:
            idx=np.load(f'idx_{layout}_{seed}.npy')
            assert np.array_equal(idx[:200],ix)
            mask=np.ones(16384,bool)
            mask[idx]=False
            dist=torch.cdist(xy,xy[idx])
            far=(dist[:,200:].amin(1)>12).cpu().numpy()&mask
            for length in [4,8,16]:
                z=3**0.5*dist/length
                k=(1+z)*torch.exp(-z)
                weight=torch.linalg.solve(k[idx],k.T)
                rows=[]
                change=[]
                for i in range(0,1000,50):
                    p=c[i:i+50]@P
                    gt=y[i:i+50]
                    delta=(gt[:,None,idx]-p[:,:,idx])@weight
                    new=p+delta
                    err=(new[:,:,idx]-gt[:,None,idx]).abs().amax(-1)
                    rows.append(score(new[:,:,mask],gt[:,mask],err))
                    change.append((delta[:,:,far].square().sum(-1).mean(1)/gt[:,far].square().sum(-1)).cpu().numpy())
                key=f'kernel_{layout}_{seed}_{length}'
                save(key,rows)
                np.save(key+'_far.npy',np.concatenate(change))


if __name__ == "__main__":
    run()

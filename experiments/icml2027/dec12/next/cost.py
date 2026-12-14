import json
import time
from pathlib import Path

import numpy as np
import torch

from darcy_proposals import project, sample


@torch.inference_mode()
def run():
    y, ix, P, _, std, prior = sample()
    c = project(prior, y, ix, P, std)
    grid=torch.arange(16384,device='cuda')
    xy=torch.stack([grid//128,grid%128],1).double()
    unused=np.setdiff1d(np.arange(16384),ix)
    records = []
    for seed in [1401,1402,1403]:
        rng=np.random.default_rng(seed)
        center=rng.choice(unused)
        for layout in ['random','cluster']:
            pool=rng.permutation(unused)
            if layout=='cluster':
                dist2=(pool//128-center//128)**2+(pool%128-center%128)**2
                pool=pool[np.argsort(dist2,kind='stable')]
            for m in [5,25,50]:
                idx=np.r_[ix,pool[:m]]
                mask=np.ones(16384,bool)
                mask[idx]=False
                key=f'{layout}_{seed}_{m}'
                np.save(key+'_idx.npy',idx)
                for method in ['standard','matern8','matern64','gaussian8']:
                    def setup():
                        if method=='standard':
                            a=P[:,idx].T*std
                            qa,ra=torch.linalg.qr(a.T)
                            return a,torch.linalg.solve_triangular(ra,qa.T@(std[:,None]*P),upper=True)
                        dist=torch.cdist(xy,xy[idx])
                        z=3**0.5*dist/(64 if method=='matern64' else 8)
                        k=torch.exp(-0.5*(dist/8)**2) if method=='gaussian8' else (1+z)*torch.exp(-z)
                        return k[idx],torch.linalg.solve(k[idx],k.T)
                    record=dict(layout=layout,seed=seed,m=m,method=method)
                    try:
                        setup_times=[]
                        for rep in range(4):
                            torch.cuda.synchronize()
                            floor=torch.cuda.memory_allocated()
                            torch.cuda.reset_peak_memory_stats()
                            t=time.perf_counter()
                            a,w=setup()
                            torch.cuda.synchronize()
                            setup_times.append((time.perf_counter()-t)*1000)
                            peak=torch.cuda.max_memory_allocated()-floor
                            if rep<3:del a,w
                        record.update(setup_ms=np.median(setup_times[1:]),setup_MB=peak/1e6,cond=torch.linalg.cond(a).item(),rank=torch.linalg.matrix_rank(a).item())
                        rows=[]
                        times=[]
                        for i in range(0,1000,50):
                            p=c[i:i+50]@P
                            gt=y[i:i+50]
                            torch.cuda.synchronize()
                            floor=torch.cuda.memory_allocated()
                            torch.cuda.reset_peak_memory_stats()
                            t=time.perf_counter()
                            new=p+(gt[:,None,idx]-p[:,:,idx])@w
                            torch.cuda.synchronize()
                            times.append((time.perf_counter()-t)*1000)
                            mem=torch.cuda.max_memory_allocated()-floor
                            err=(new[:,:,idx]-gt[:,None,idx]).abs().amax(-1)
                            mse=(new[:,:,mask]-gt[:,None,mask]).square().sum(-1)/gt[:,mask].square().sum(-1)[:,None]
                            rows.append(torch.stack([(err<=1e-6).double().mean(1),err.amax(1),mse.mean(1)],1).cpu().numpy())
                            del new
                        data=np.concatenate(rows)
                        np.save(key+'_'+method+'.npy',data)
                        record.update(batch_ms=np.median(times[1:]),batch_MB=mem/1e6,valid=data[:,0].mean(),err=data[:,1].max(),mse=data[:,2].mean())
                        del w,a
                    except torch.linalg.LinAlgError as e:
                        record.update(failure=str(e))
                    records.append(record)
                    print(json.dumps(record), flush=True)
    Path("cost.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    run()

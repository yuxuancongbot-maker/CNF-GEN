import numpy as np,json
from pathlib import Path
keys=['valid','maxerr','mse','es','div']
out={}
def arm(name,files,n):
    a=np.stack([np.load(f+'.npy') for f in files])
    assert a.shape==(len(files),n,5)
    assert np.isfinite(a[:,:,:4]).all()
    if name.endswith('_base'):
        assert (a[:,:,0]==0).all()
        a[:,:,4]=0
    else:
        assert (a[:,:,0]==1).all() and np.isfinite(a).all()
    if name.endswith(('_mean','zero_prior')):
        assert a[:,:,4].max()<1e-5
        a[:,:,4]=0
    b=a.mean(0)
    out[name]=dict(zip(keys,b.mean(0)))
    if name.endswith('_base'):out[name]['div']=None
    out[name]['worst']=a[:,:,1].max()
    out[name]['layout_mse']=a[:,:,2].mean(1).tolist()
    print(name,' '.join(f'{x:.6g}' for x in b.mean(0)),a[:,:,1].max())
    return b
def ci(name,a,b):
    delta=a[:,2:]-b[:,2:]
    n=len(delta)
    rng=np.random.default_rng(2027)
    boot=np.vstack([delta[rng.integers(n,size=(100,n))].mean(1) for _ in range(100)])
    bounds=np.quantile(boot,[.025,.975],axis=0)
    out[name]={k:[float(v),float(l),float(h)] for k,v,l,h in zip(keys[2:],delta.mean(0),*bounds)}
    print(name,np.round(bounds,8))
for basis in ['neural','bspline']:
    k='burg_'+basis+'_'
    m={s:arm(k+s,[k+s],500) for s in ['stepwise_qr','terminal_qr','zero_prior']}
    for s in ['terminal_qr','zero_prior']:
        ci(k+'step_minus_'+s,m['stepwise_qr'],m[s])
for layout in ['random','local']:
    k='dar_'+layout+'_'
    m={s:arm(k+s,[k+str(seed)+'_'+s for seed in (211,212,213)],1000) for s in ['base','standard','euclidean','mean']}
    for s in ['euclidean','mean']:
        ci(k+'standard_minus_'+s,m['standard'],m[s])
    ci(k+'standard_minus_base',m['standard'],m['base'])
    del out[k+'standard_minus_base']['div']
Path('summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))

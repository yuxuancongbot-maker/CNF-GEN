import numpy as np,json,csv
def ci(x):
    rng=np.random.default_rng(2027)
    n=len(x)
    vals=np.concatenate([x[rng.integers(0,n,(200,n))].mean(axis=1) for _ in range(50)])
    return [float(x.mean()),*np.quantile(vals,[.025,.975]).tolist()]
out={}
for layout in ['local','random']:
    data={}
    for arm in ['base','standard','matern8','matern64','gaussian8']:
        a=np.stack([np.load(f'{layout}_{seed}_{arm}.npy') for seed in range(901,907)])
        assert a.shape==(6,1000,6)
        if arm!='base':
            assert np.isfinite(a).all() and a[:,:,0].min()==1
        data[arm]=a
        row=dict(valid=a[:,:,0].mean(),maxerr=a[:,:,1].max(),mse=a[:,:,2].mean(),es=a[:,:,3].mean(),far=a[:,:,5].mean(),layout_mse=a[:,:,2].mean(1).tolist())
        out[layout+'_'+arm]=row
        print(layout,arm,row['mse'],row['es'],row['far'],row['maxerr'])
    for arm in ('base','standard','matern64','gaussian8'):
        diff=data['matern8']-data[arm]
        row={k:ci(diff[:,:,i].mean(0)) for i,k in [(2,'mse'),(3,'es'),(5,'far')]}
        row['layout_wins']=int((diff[:,:,2].mean(1)<0).sum())
        out[layout+'_vs_'+arm]=row
        print(arm,row['mse'],row['layout_wins'])
json.dump(out,open('stats.json','w'),indent=2,allow_nan=False)

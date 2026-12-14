import numpy as np,json,csv
def ci(x):
    rng=np.random.default_rng(2027)
    n=len(x)
    vals=np.concatenate([x[rng.integers(0,n,(200,n))].mean(axis=1) for _ in range(50)])
    return [float(x.mean()),*np.quantile(vals,[.025,.975]).tolist()]
out={}
from pathlib import Path
records = json.loads(Path("cost.json").read_text())
assert len(records)==72
for layout in ['random','cluster']:
    for m in [5,25,50]:
        for method in ['standard','matern8','matern64','gaussian8']:
            a=[x for x in records if (x['layout'],x['m'],x['method'])==(layout,m,method)]
            assert len(a)==3
            key=f'{layout}_{m}_{method}'
            out[key]=dict(mse=np.mean([r['mse'] for r in a]),valid=np.mean([r['valid'] for r in a]),cond_max=max(r['cond'] for r in a),rank_min=min(r['rank'] for r in a),worst=max(r['err'] for r in a))
            print(key,*[f'{x:.5g}' for x in out[key].values()])
for method in ['standard','matern8','matern64','gaussian8']:
    a=[r for r in records if r['method']==method]
    out[method]={k:np.median([r[k] for r in a]) for k in ['setup_ms','batch_ms','setup_MB','batch_MB']}
    print(method,out[method])
for seed in [211,212,213]:
    h1=('../confirm/matched.csv' if seed==211 else f'../confirm/matched{seed}.csv')
    h2=[x for x in csv.DictReader(open('../confirm/replay_ledger.csv')) if x['arm']==f'fm_h2_seed{seed}']
    groups=[]
    for rows in [list(csv.DictReader(open(h1))),h2]:
        rows.sort(key=lambda x:(int(x['episode_id']),int(x['draw'])))
        keys=[(x['episode_id'],x['clip'],x['draw']) for x in rows]
        assert len(set(keys))==len(rows)==1000 and all(x['available']=='True' and not x['error'] for x in rows)
        if groups: assert prev==keys
        prev=keys
        groups.append(np.array([r['exec_ok']=='True' for r in rows]).reshape(100,10).mean(1))
    arm=json.load(open('../confirm/common.json' if seed==211 else f'../confirm/common{seed}.json'))
    arm.update(rate=[g.mean() for g in groups],difference=ci(groups[1]-groups[0]))
    out[str(seed)]=arm
    print(seed,arm['rate'],arm['difference'])
json.dump(out,open('aggregate.json','w'),indent=2)

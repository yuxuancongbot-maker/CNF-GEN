import numpy as np,json,csv
def ci(x):
    rng=np.random.default_rng(2027)
    n=len(x)
    vals=np.concatenate([x[rng.integers(0,n,(200,n))].mean(axis=1) for _ in range(50)])
    return [float(x.mean()),*np.quantile(vals,[.025,.975]).tolist()]
out={}
groups={}
for name in ['fm_euclid_seed211','fm_h2_seed211','velocity','matched']:
    src='replay_ledger.csv' if name.startswith('fm') else name+'.csv'
    rows=sorted([r for r in csv.DictReader(open(src)) if r['arm']==name],key=lambda r:(int(r['episode_id']),int(r['draw'])))
    assert len(rows)==1000 and all(r['available']=='True' and not r['error'] for r in rows)
    keys=[(r['episode_id'],r['draw'],r['clip']) for r in rows]
    assert len(set(keys))==1000 and len(set(k[0] for k in keys))==100
    if groups: assert keys==prev
    prev=keys
    arr=np.array([[r['exec_ok']=='True',float(r['acc_rms_rad_s2']),float(r['torque_sat_pct'])] for r in rows])
    groups[name]=arr.reshape(100,10,3).mean(1)
    out[name]=arr.mean(0).tolist()
for name in ('velocity','matched','fm_euclid_seed211'):
    out['h2_minus_'+name]=ci(groups['fm_h2_seed211'][:,0]-groups[name][:,0])
print(out)
json.dump(out,open('paired.json','w'),indent=2)

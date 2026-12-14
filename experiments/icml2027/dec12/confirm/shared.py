from robot import r,np,here,mujoco
import csv,json,sys
seed = int(sys.argv[1]) if len(sys.argv)>1 else 211
suffix = "" if seed == 211 else str(seed)
assert mujoco.__version__=='2.3.7'
data=r.src_common.load_pose_dataset(str(r.SOURCE/'data/pose_dataset_eval.npz'))
model,site,link=r.src_common.load_scene()
out={}
import numpy as np,json,csv
def ci(x):
    rng=np.random.default_rng(2027)
    n=len(x)
    vals=np.concatenate([x[rng.integers(0,n,(200,n))].mean(axis=1) for _ in range(50)])
    return [float(x.mean()),*np.quantile(vals,[.025,.975]).tolist()]
rows=list(csv.DictReader(open(f'matched{suffix}.csv')))
old={(x['clip'],x['draw']) for x in csv.DictReader(open('replay_ledger.csv')) if x['arm']==f'fm_h2_seed{seed}' and x['exec_ok']=='True'}
for x in rows:
    x['exec_ok']=x['exec_ok']=='True' and (x['clip'],x['draw']) in old
out={'shared':sum(x['exec_ok'] for x in rows)}
arms=[]
for path in (here/f'matched{suffix}.npz',r.SOURCE/f'predictions/smooth_seed{seed}.npz'):
    div=r.compute_diversity(rows,path,data,model,site,link)
    arms.append(np.array([[x['ee_path_rms_mm'],x['elbow_path_rms_mm']] for x in div['per_clip'] if x['n_success_draws']>=2]))
out['clips']=len(arms[0])
out['h1']=arms[0].mean(0).tolist()
out['h2']=arms[1].mean(0).tolist()
out['delta']=[ci(x) for x in (arms[1]-arms[0]).T]
print(out)
json.dump(out,open(f'common{suffix}.json','w'),indent=2)

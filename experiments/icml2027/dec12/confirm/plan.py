from robot import r,np,here,mujoco
import csv,json
assert mujoco.__version__=='2.3.7'
data=r.src_common.load_pose_dataset(str(r.SOURCE/'data/pose_dataset_eval.npz'))
model,site,link=r.src_common.load_scene()
out={}
for arm in ('velocity','matched','fm_h2_seed211','fm_euclid_seed211'):
    old=arm.startswith('fm_')
    path=r.SOURCE/'predictions'/('smooth_seed211.npz' if 'h2' in arm else 'euclidean_seed211.npz') if old else here/(arm+'.npz')
    rows=[x for x in csv.DictReader(open('replay_ledger.csv' if old else arm+'.csv')) if x['arm']==arm]
    for row in rows:
        row['exec_ok']=row['exec_ok']=='True'
        row['available']=row['available']=='True'
        for key in ['clip','episode_id','draw']:row[key]=int(row[key])
    result=r.compute_planning_metrics(r.load_npz(path),data,model,site,link)
    div=r.compute_diversity(rows,path,data,model,site,link)
    out[arm]=dict(plan=result,div=div)
    print(arm,str(result)[:240],str(div)[:160])
json.dump(out,open('plan.json','w'),default=lambda x:x.tolist(),indent=2)

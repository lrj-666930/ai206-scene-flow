"""Re-evaluate exported residual flows on the same source points as the benchmark."""
import csv,hashlib,sys
from pathlib import Path
from collections import defaultdict
import torch,numpy as np,h5py
from src.utils.eval_metric import OfficialMetrics,evaluate_leaderboard,evaluate_leaderboard_v2
torch.set_num_threads(1)
root=Path(sys.argv[1])
group=sys.argv[2]
out=root/group
def read(f):
 with f.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
pairs=read(Path(__file__).with_name(group+'.csv'))
if '--first' in sys.argv:pairs=pairs[:1]
rows=read(out/'runs.csv')
key=lambda r:(r['key'],r['scene'],r['seed'],r['name'])
assert len(rows)==4*len(pairs) and set(map(key,rows))=={(p['key'],p['scene'],str(s),n) for p in pairs for s in (42069,42070) for n in ('A','96x6')}
groups=defaultdict(list)
details=[]
for r in rows:
 k,s,seed,n=key(r)
 with np.load(out/'predictions'/f'{k}_{seed}_{n}.npz',allow_pickle=False) as z:
  flow,idx,p=[z[x] for x in ('prediction','source_indices','ego_points')]
 assert hashlib.sha256(flow.tobytes()).hexdigest()==r['flow_hash'] and np.isfinite(flow).all()
 with h5py.File(root/'data'/(s+'.h5')) as f:
  from coordinates import check_frame
  check_frame(f,k.split('_')[-1])
  a=f[k.split('_')[-1]]
  x=a['lidar'][:,:3].astype('float32')
  eg=a['ego_motion'][:].astype('float32')
  np.testing.assert_array_equal(idx,np.flatnonzero((np.abs(x)<=[51.2,51.2,3]).all(1)&~a['ground_mask'][:].ravel().astype(bool)))
  assert flow.shape==p.shape==(len(idx),3)
  np.testing.assert_allclose(x[idx]@eg[:3,:3].T+eg[:3,3],p,atol=2e-5,rtol=0)
  valid=a['flow_is_valid'][:].ravel().astype(bool)
  gt=a['flow'][:].astype('float32')
  cls=a['flow_category_indices'][:].ravel()
  mask=(valid&a['eval_mask'][:].ravel().astype(bool)&np.isfinite(gt).all(1)&(np.linalg.norm(x[:,:2],axis=1)<=35))[idx]
 rigid=p-x[idx]
 err=np.linalg.norm(flow-(gt[idx]-rigid),axis=1)
 dyn=np.linalg.norm(gt[idx]-rigid,axis=1)>=.05
 assert mask.sum()==int(r['points']) and (mask&dyn).sum()==int(r['dynamic_points'])
 d=dict(key=k,scene=s,seed=seed,method=n,seconds=float(r['total_seconds']),steps=int(r['steps']))
 for f,m in zip(['epe_all','epe_dynamic','epe_static'],[mask,mask&dyn,mask&~dyn]):
  d[f]=float(err[m].mean()) if m.any() else None
  assert (not r[f] and d[f] is None) or abs(d[f]-float(r[f]))<1e-6,(k,f)
 ids=idx[mask]
 args=tuple(map(torch.from_numpy,(flow[mask],np.zeros_like(flow[mask]),x[ids],(gt[idx]-rigid)[mask],valid[ids],cls[ids])))
 from src.utils.av2_eval import FOREGROUND_BACKGROUND_BREAKDOWN
 fg=np.isin(cls[ids],list(FOREGROUND_BACKGROUND_BREAKDOWN.values())[1])
 moving=dyn[mask]
 for label,select in [('FD',moving&fg),('FS',~moving&fg),('BS',~moving&(cls[ids]==0))]:
  d[label]=float(err[mask][select].mean()) if select.any() else None
 batch=evaluate_leaderboard(*args),evaluate_leaderboard_v2(*args),d
 for subset in ('all',s):groups[n,subset].append(batch)
 details.append(d)
def summary(n,s):
 batches=groups[n,s]
 def avg(k):
  v=[r[k] for _,_,r in batches if r[k] is not None]
  return np.mean(v) if v else ''
 def per_seed(seed):
  met=OfficialMetrics()
  for a,b,d in batches:
   if int(d['seed'])==int(seed):met.step(a,b)
  met.normalize()
  return met.bucketed['Mean']['Dynamic']
 scores=[per_seed(seed) for seed in [42069,42070]] if avg('FD')!='' else []
 times=[r['seconds'] for _,_,r in batches]
 p95=np.percentile(times,95) if group=='pairs' else np.mean([np.percentile([d['seconds'] for _,_,d in batches if int(d['seed'])==int(seed)],95) for seed in [42069,42070]])
 e=[avg(x) for x in ('FD','FS','BS')]
 return dict(method=n,scene=s,runs=len(batches),overall_m=avg('epe_all'),dynamic_m=avg('epe_dynamic'),static_m=avg('epe_static'),FD_m=e[0],FS_m=e[1],BS_m=e[2],three_way_m=np.mean(e) if '' not in e else '',dynamic_BNEPE=np.mean(scores) if scores else '',mean_s=avg('seconds'),p95_s=p95,steps=avg('steps'))
def save(name,rows):
 with (out/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
save('rescored.csv',details)
save('summary.csv',[summary(n,'all') for n in ('A','96x6')])
save('scenes.csv',[summary(n,s) for n,s in sorted(groups) if s!='all'])
print((out/'summary.csv').read_text())

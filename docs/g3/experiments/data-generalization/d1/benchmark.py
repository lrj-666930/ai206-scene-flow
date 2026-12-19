from pathlib import Path
import sys,os,json,pickle,random,hashlib,time
root=Path.cwd()
H=root/'repo/experiments/g3-heldout-av2-20261216'
code=root/'repo/experiments/fastnsf-graph-controls-20261213/code'
sys.path.insert(0,str(code))
from run_controls import base,one,load,sha,read,dump,csvout,SEEDS,torch,np
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
out=root/'results'
ref=read(H/'freeze.json')
rows=read(H/'pairs.json')
assert len(rows)==15
for p,h in ref['files'].items():
 if p.startswith('data/'):assert sha(root/p)==h
assert not {x['scene'] for x in rows}&{r['scene'] for r in read(root/'combined.json')}
weight=Path('../fastnsf_adaptive/results/E_mlp.pkl')
assert sha(weight)==ref['weight']
models={'G3':pickle.loads(weight.read_bytes())}
for seed in (42069,42070,42071):
 p=Path(f'D1-{seed}.pkl')
 assert sha(p)==read(out/f'fit-{seed}.json')['sha256']
 models[p.stem]=pickle.loads(p.read_bytes())
names=list(models)
for m in models.values():m.predict(np.zeros((1,19)))
config=dict(models=names,seeds=SEEDS,repeats=2,threshold=.05,window=160,cap=500,min_delta=.00005,patience=10,gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch_version=str(torch.__version__),original=sha(weight),source=sha(code/'accelerated.py'))
if (out/'config.json').exists():assert read(out/'config.json')==config
else:dump(out/'config.json',config)
for row in rows:
 row['path']=str(root/'data'/(row['scene']+'.h5'))
 base.prepare_dt(base.load_pair(row),root)
 c=load(row,root)
 dt=sha(root/'dt_cache'/(row['key']+'.pt'))
 tasks=[(s,j,n) for s in SEEDS for j in [0,1] for n in names]
 random.Random(int(row['a'])%100000).shuffle(tasks)
 for s,j,n in tasks:
  ident=f"{row['key']}_{s}_{n}_r{j}"
  folder=out/'runs'/ident
  if (folder/'metrics.json').exists():
   old=read(folder/'metrics.json')
   assert old['dt_sha256']==dt and sha(folder/'prediction.npz')==old['prediction_sha256']
   continue
  p,m,ds,objs=one(c,'G3',s,models[n])
  assert m['graph_replays']==m['steps']-3 and np.isfinite(p).all()
  m.update(model=n,run_id=ident,repeat=j,dt_sha256=dt)
  folder.mkdir(exist_ok=True,parents=True)
  np.savez_compressed(folder/'prediction.npz',residual_flow=p,source_indices=c['indices'],best_step=m['best_step'])
  m['prediction_sha256']=sha(folder/'prediction.npz')
  dump(folder/'decisions.json',ds)
  csvout(folder/'objects.csv',objs)
  dump(folder/'temp.json',m)
  (folder/'temp.json').rename(folder/'metrics.json')
  print(ident,m['total_seconds'],flush=True)
 del c
runs=[read(p) for p in sorted((out/'runs').glob('*/metrics.json'))]
assert len(runs)==240
csvout(out/'per_run.csv',runs)
print('BENCH_OK')

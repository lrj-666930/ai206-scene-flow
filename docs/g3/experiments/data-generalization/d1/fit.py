from trajectory import *
import time,pickle,collections,sklearn
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
orig=Path('../fastnsf_adaptive/results')
H=Path('repo/experiments/g3-heldout-av2-20261216')
held={r['scene'] for r in read(H/'pairs.json')}
old=read(orig/'split.json')
valid={x['scene'] for x in old if x['split']!='train'}
pairs=[x for x in old if x['split']=='train']
assert len(pairs)==24
initial=read(orig/'training_samples.json')
assert samples(orig)==initial
assert collections.Counter(x['split'] for x in initial)=={'train':582,'val':197}
train=[x for x in initial if x['split']=='train']
val=[x for x in initial if x['split']=='val']
extra=[]
for prefix in ids.values():
 rows=read(next(Path('raw').glob(prefix+'*/verified.json')))
 assert len(rows)==12 and all(r['scene'].startswith(prefix) and r['dynamic']>0 for r in rows)
 pairs+=rows
 out=Path('new')/prefix
 assert read(out/'complete.json')['trajectories']==24
 rec=[check(out/'runs'/f"{r['key']}_{seed}_trajectory",r,seed) for r in rows for seed in (42069,42070)]
 assert rec==read(out/'metrics.json')
 extra+=rec
 data=samples(out)
 assert data==read(out/'samples.json')
 train+=data
assert len({r['key'] for r in pairs})==len(pairs)==120
cnt=collections.Counter(r['scene'] for r in pairs)
assert len(cnt)==10 and set(cnt.values())=={12} and not set(cnt)&(held|valid)
assert all(x['scene'] in cnt and x['split']=='train' for x in train)
assert {x['key'] for x in train}=={r['key'] for r in pairs}
assert len(extra)==192
dest=Path('results');dest.mkdir(exist_ok=True)
base.csvout(dest/'manifest.csv',pairs)
base.csvout(dest/'trajectories.csv',extra)
base.csvout(dest/'scenes_train.csv',[dict(scene=s,pairs=n,decisions=sum(r['scene']==s for r in train)) for s,n in cnt.items()])
save(Path('combined.json'),json.dumps(train+val,allow_nan=False).encode())
X,y,Xv,yv=[np.array([r[k] for r in rows]) for rows in (train,val) for k in ('features','gains')]
assert X.shape==(len(train),19) and all(np.isfinite(m).all() for m in (X,y,Xv,yv))
print('DATA_OK',len(train),len(val),flush=True)
f=orig/'E_mlp.pkl'
assert hashlib.sha256(f.read_bytes()).hexdigest()==read(H/'freeze.json')['weight']
g3=pickle.loads(f.read_bytes())
baseline=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(32,16),max_iter=600,early_stopping=False,alpha=.1,random_state=42069))
for k,v in baseline.get_params().items():
 if '__' in k and k in g3.get_params():assert v==g3.get_params()[k],k
stats=[]
for seed in [42069,42070,42071]:
 path=Path(f'D1-{seed}.pkl')
 meta=dest/f'fit-{seed}.json'
 if not meta.exists():
  model=clone(baseline).set_params(mlpregressor__random_state=seed)
  st=time.monotonic();model.fit(X,y);elapsed=time.monotonic()-st
  pred=model.predict(Xv)
  utility={str(t):float(np.where(pred[:,-1]>t,yv[:,-1]-.03,0).mean()) for t in (.02,.05,.1,.2)}
  save(path,pickle.dumps(model))
  m=model[-1]
  rec=dict(seed=seed,n=len(train),val=len(val),seconds=elapsed,iterations=m.n_iter_,mae=float(abs(pred-yv).mean()),utility=utility,best_validation=max(utility,key=utility.get),fixed_threshold=.05,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),sklearn=sklearn.__version__,params=m.get_params(),loss=m.loss_curve_)
  save(meta,json.dumps(rec,default=float).encode())
 stats.append(read(meta))
 print(seed,stats[-1]['mae'],flush=True)
print('FIT_OK')

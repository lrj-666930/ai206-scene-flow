from run_controls import *
import json, hashlib, os
root=Path.cwd()
out=root/'results'
out.mkdir(exist_ok=True)
weight=root/'E_mlp.pkl'
assert sha(weight)=='92364f21d68e47b24f6982cd81f74c4d734cc84bc95ca1484be0ffff0ab4142c'
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
z=np.load('frozen.npz')
s=StandardScaler()
s.mean_,s.scale_,s.n_features_in_=z['mean'],z['scale'],19
n=MLPRegressor(hidden_layer_sizes=(32,16),alpha=.1,max_iter=600,random_state=42069)
n.coefs_,n.intercepts_=[[z[t+str(i)] for i in range(3)] for t in ['w','b']]
n.n_layers_,n.n_outputs_,n.out_activation_,n.n_features_in_=4,3,'identity',19
model=make_pipeline(s,n)
for x,y in [(z['x'],z['y']),(z['x'].astype('float32'),z['y32'])]:
    print(x.dtype,np.abs(model.predict(x)-y).max())
    np.testing.assert_allclose(model.predict(x),y,atol=2e-6,rtol=1e-10)
print(model.predict(np.zeros((1,19))))
if len(sys.argv)>1:
    warm=next(r for r in read(HERE/'split_original.json') if r['split']=='test')
    warm['path']=str(Path(sys.argv[1])/(warm['scene']+'.h5'))
    base.prepare_dt(base.load_pair(warm),root)
    smoke(warm,root,out,model)
    print('passed')
    sys.exit()
assert len(read(out/'validation.json'))==6 and all(equivalent(v) for v in read(out/'validation.json'))
rows=read(root/'pairs.json')
names=['A_CG','B500_CG','G3']
assert len(rows)==15 and len({r['key'] for r in rows})==15
assert not ({r['scene'] for r in rows}&{r['scene'] for r in read(HERE/'split_original.json')})
env=dict(revision='169bf44fa30ffd4e7a439d4fb29f9e661742654b',weight=sha(weight),export_sha=sha(root/'frozen.npz'),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,python=sys.version,
 versions={n:importlib.metadata.version(n) for n in ['torch','numpy','h5py','FastGeodis','scikit-learn']},
 seeds=SEEDS,repeats=2,methods=names,patience=10,min_delta=.00005,threshold=.05,window=160,caps=[5000,500,500],
 files={str(f.relative_to(root)):sha(f) for f in [root/'pairs.json',root/'bench.py',root/'prepare_hold.py',*HERE.rglob('*.py'),*sorted((root/'data').glob('*.h5'))]})
if (out/'freeze.json').exists():assert read(out/'freeze.json')==env
dump(out/'freeze.json',env)
print('Frozen',sha(out/'freeze.json'))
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
        if (folder/'metrics.json').exists():continue
        p,m,ds,objs=one(c,n,s,model)
        assert m['graph_replays']==m['steps']-3 and (n!='B500_CG' or m['steps']==500)
        m.update(run_id=ident,repeat=j,dt_sha256=dt)
        folder.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(folder/'prediction.npz',residual_flow=p,source_indices=c['indices'],best_step=m['best_step'])
        m['prediction_sha256']=sha(folder/'prediction.npz')
        dump(folder/'decisions.json',ds)
        csvout(folder/'objects.csv',objs)
        dump(folder/'metrics.json',m)
        print(ident,m['total_seconds'],m['epe_dynamic'])
    del c
runs=[read(p) for p in sorted((out/'runs').glob('*/metrics.json'))]
assert len(runs)==180
csvout(out/'per_run.csv',runs)
print('complete')

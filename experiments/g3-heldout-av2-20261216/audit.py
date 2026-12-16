from pathlib import Path
import csv,hashlib,json,sys,pickle
import numpy as np
root,weight=map(Path,sys.argv[1:])
out=root/'results'
def read(p):return json.loads(p.read_text())
def table(n):return list(csv.DictReader((out/n).open(encoding='utf-8-sig')))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
runs=table('per_run.csv')
cfg=read(out/'freeze.json')
assert sha(weight)==cfg['weight']=='92364f21d68e47b24f6982cd81f74c4d734cc84bc95ca1484be0ffff0ab4142c'
model=pickle.load(weight.open('rb'))
pairs=read(root/'pairs.json')
assert len(pairs)==15 and len(set(r['scene'] for r in pairs))==3
assert sha(root/'pairs.json')==cfg['files']['pairs.json']
idx={(r['key'],int(r['seed']),r['model'],int(r['repeat'])):r for r in runs}
assert len(runs)==len(idx)==180
diff=[];decisions=[]
for p in pairs:
    key=p['key']
    assert len({r['dt_sha256'] for r in runs if r['key']==key})==1
    for seed in cfg['seeds']:
        a,b,g=[[idx[key,seed,name,j] for j in (0,1)] for name in cfg['methods']]
        assert len({r['points'] for r in a+b+g})==1
        for x,y in [a,b,g]:
            for f in ['prediction_sha256','best_step','steps','epe_all']:assert x[f]==y[f]
        assert int(b[0]['steps'])==500
        assert a[0]['steps']==g[0]['base_stop'] or int(a[0]['steps'])>=500
        for r in g:
            for d in read(out/'runs'/r['run_id']/'decisions.json'):
                if 'features' not in d:continue
                pred=model.predict(np.asarray([d['features']],dtype=float))[0]
                diff.append(float(np.max(np.abs(pred-d['predicted_gain']))))
                assert (pred[-1]>.05 and d['step']<500)==(d['action']=='continue')
                decisions.append([r['run_id'],d['step'],d['action'],d['predicted_gain'][-1],pred[-1],diff[-1]])
assert max(diff)<1e-9
with (out/'decisions.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['run_id','step','action','gpu_host_gain_m','original_gain_m','max_abs_diff']);w.writerows(decisions)
for r in table('summary.csv'):
    frames=[f for f in table('frames.csv') if f['model']==r['model']]
    assert len(frames)==30
    for k in ['EPE_m','FD_m','FS_m','BS_m','three_way_m']:
        assert abs(np.mean([float(f[k]) for f in frames])-float(r[k]))<1e-9
    t=[float(m['total_seconds']) for m in runs if m['model']==r['model']]
    np.testing.assert_allclose([np.mean(t),np.percentile(t,95)],[float(r['mean_s']),float(r['p95_s'])])
res=dict(runs=len(runs),unique_predictions=90,controller_decisions=len(diff),max_abs_error=max(diff),changed_actions=0,shared_dt_pairs=15)
print(res)
(out/'audit.json').write_text(json.dumps(res,indent=2))

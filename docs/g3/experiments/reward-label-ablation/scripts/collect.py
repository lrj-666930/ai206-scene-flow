"""Run from a fresh sibling of g3-d1-v1 with original adaptive.py on PYTHONPATH."""
from pathlib import Path
import json, csv, inspect, tempfile, hashlib, shutil, sys, time
import adaptive as a
import numpy as np
import h5py, torch

D=Path('../g3-d1-v1')
O=Path('../fastnsf_adaptive/results')
def read(p): return json.loads(p.read_bytes())
def rows():
    return list(csv.DictReader((D/'results/manifest.csv').open(encoding='utf-8-sig')))+[r for r in read(O/'split.json') if r['split']=='val']

def masks(c):
    r=c['row']
    with h5py.File(r['path']) as f:
        h=f[r['a']]
        ids=c['indices'][c['score']]
        x=h['lidar'][:,:3].astype('f4')[ids]
        eg=h['ego_motion'][:]
        rigid=x@eg[:3,:3].T+eg[:3,3]-x
        gt=h['flow'][:][ids]
        fg=c['ids'][c['score']]>0
        if 'flow_category_indices' in h:
            np.testing.assert_array_equal(fg,h['flow_category_indices'][:].ravel()[ids]>0)
        dyn=(torch.from_numpy(gt-rigid).norm(dim=1)>=.05).numpy()
        return rigid,gt,(fg&dyn,fg&~dyn,~fg&~dyn)

def collect(r):
    key=r['key']
    dest=Path('records')/key
    if (dest/'verified.json').exists(): return
    dest.mkdir(parents=True,exist_ok=True)
    c=a.load_pair(r)
    rigid,gt,ms=masks(c)
    def measure(flow):
        pred=flow.detach().cpu().numpy()[c['score']]+rigid
        err=np.linalg.norm(pred.astype(float)-gt.astype(float),axis=1)
        return [float(err[m].sum()/(m.sum()+1e-8)) if m.any() else None for m in ms]
    old=(O/'dt_cache'/(key+'.pt')).exists()
    cache=O if old else Path.cwd()
    assert shutil.disk_usage('.').free>2**31
    a.prepare_dt(c,cache)
    src=inspect.getsource(a.run)
    mark='decisions.append(dict(step=step,features=feat.tolist(),**met))'
    assert src.count(mark)==1
    env=dict(vars(a),measure=measure)
    exec(src.replace(mark,mark.replace('**met','classes=measure(best_flow),best_step=best_step,**met')),env)
    checks=[]
    for seed in [42069,42070]:
        name=f'{key}_{seed}_trajectory'
        ref=(O if old else D/'new'/key[:8])/'runs'/name
        p=dest/name
        if not p.exists():
            tmp=Path(tempfile.mkdtemp(dir=dest))
            env['run'](c,'trajectory',seed,tmp,cap=500,profile=True)
            (tmp/'runs'/name).rename(p)
        m=read(p/'metrics.json')
        hist=read(ref/'metrics.json')
        dec=read(p/'decisions.json')
        assert m['steps']==500 and m['init_sha256']==hist['init_sha256']
        assert m['dt_sha256']==hashlib.sha256(c['dt_ref'].cpu().numpy().tobytes()).hexdigest()
        assert all(len(x['features'])==19 and np.isfinite(x['features']).all() and all(v is None or np.isfinite(v) for v in x['classes']) for x in dec)
        with np.load(p/'prediction.npz') as z:
            np.testing.assert_array_equal(z['source_indices'],c['indices'])
            assert np.isfinite(z['residual_flow']).all()
        same=[{k:v for k,v in x.items() if k not in ('classes','best_step')} for x in dec]==read(ref/'decisions.json')
        info=dict(key=key,seed=seed,dt_same=m['dt_sha256']==hist['dt_sha256'],same=same,states=len(dec),counts=[int(x.sum()) for x in ms],sec=m['total_seconds'])
        print(info,flush=True)
        checks.append(info)
    a.dump(dest/'verified.tmp',checks)
    (dest/'verified.tmp').rename(dest/'verified.json')
    if not old:
        file=cache/'dt_cache'/(key+'.pt')
        assert not file.is_symlink() and file.resolve().parent==Path.cwd()/'dt_cache'
        file.unlink()

if __name__=='__main__':
    data=rows()
    assert len(data)==128
    for r in data[:int(sys.argv[1])]: collect(r)
    print('COLLECT_OK')

"""CUDA Graph replay gate and measured inference. No historical data writes."""
import inspect,sys,time,random,pickle,hashlib,json,shutil
from pathlib import Path
D=Path('../g3-d1-v1')
O=Path('../fastnsf_adaptive/results')
sys.path.insert(0,str(D/'repo/experiments/fastnsf-graph-controls-20261213/code'))
from run_controls import base,one,load,sha,read,dump,csvout,SEEDS,torch,np
import accelerated
from collect import masks
from sklearn.neural_network import MLPRegressor

# Same reference routine; only substitute the calibrated threshold.
source=inspect.getsource(accelerated.accelerated)
assert source.count('float(pred[-1]),.05')==1
source=source.replace('float(pred[-1]),.05','float(pred[-1]),threshold').replace('threshold_m=.05','threshold_m=threshold')
def runner(threshold,observe=None):
    text=source
    if observe is not None:
        marker='            if step%10==0:'
        assert text.count(marker)==1
        text=text.replace(marker,"""            if action=='decide' or step==500:
                observe(step,best_flow,int(best_idx) if history_gpu is not None else best_step,features if action=='decide' else None)
"""+marker)
    env=dict(vars(accelerated),threshold=threshold,observe=observe)
    exec(text,env)
    return env['accelerated']

def digest(v):return hashlib.sha256(v.tobytes()).hexdigest()
def score(p,c,aux):
    rigid,gt,ms=aux
    pred=p[c['score']]+rigid
    err=np.linalg.norm(pred.astype(float)-gt.astype(float),axis=1)
    cats=[float(err[m].sum()/(m.sum()+1e-8)) if m.any() else None for m in ms]
    m,_=base.score(p,c)
    return dict(fd=cats[0],fs=cats[1],bs=cats[2],tw=float(np.mean(cats)) if None not in cats else None,
                overall=m['epe_all'],dynamic=m['epe_dynamic'],flow=digest(p))

class Always:
    def predict(self,x):return [[1.,1.,1.]]
def full(c,seed,aux):
    path=[]
    def observe(step,flow,best,x):
        p=flow.detach().cpu().numpy()
        path.append(dict(t=step,best=best,x=x.tolist() if x is not None else None,**score(p,c,aux)))
    p,m,ds,_=runner(.05,observe)(c,'G3',seed,Always())
    assert m['steps']==500 and path[-1]['flow']==digest(p)
    return path

def replay(path,model,threshold):
    for d in path:
        if d['t']==500 or model.predict(np.asarray([d['x']]))[0][-1]<=threshold:return d
    raise ValueError()

def cache_for(row):
    if row['split']=='regression':return D
    if (O/'dt_cache'/(row['key']+'.pt')).exists():return O
    return Path.cwd()

def inputs(row):
    cache=cache_for(row)
    file=cache/'dt_cache'/(row['key']+'.pt')
    if not file.exists():
        assert cache==Path.cwd() and shutil.disk_usage('.').free>2**31
        base.prepare_dt(base.load_pair(row),cache)
    c=load(row,cache)
    return c,masks(c),file

def finish(file):
    if file.parent==Path.cwd()/'dt_cache':
        assert not file.is_symlink() and file.resolve().parent==file.parent
        file.unlink()

def validation(row):
    folder=Path('validation')/row['key']
    if (folder/'verified.json').exists():return
    c,aux,file=inputs(row)
    dt=sha(file)
    frozen=pickle.loads((O/'E_mlp.pkl').read_bytes())
    checks=[]
    for seed in SEEDS:
        path=full(c,seed,aux)
        for model,threshold in [(frozen,.05),(Always(),2.),(Always(),.05)]:
            expected=replay(path,model,threshold)
            p,m,ds,_=runner(threshold)(c,'G3',seed,model)
            got=score(p,c,aux)
            check=dict(seed=seed,threshold=threshold,dt=dt,steps=m['steps'],best=m['best_step'],**got)
            checks.append(check)
            assert (m['steps'],m['best_step'])==(expected['t'],expected['best']) and all(expected[k]==v for k,v in got.items()),(expected,check)
        dump(folder/f'{seed}.json',path)
        assert read(folder/f'{seed}.json')==path
    dump(folder/'verified.json',checks)
    finish(file)
    print('verified',row['key'],flush=True)
if __name__=='__main__':
    for row in read('manifest.json'):
        if row['split']=='val': validation(row)
    print('GATE_OK')

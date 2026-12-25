from pathlib import Path
import sys,shutil,pickle,gc
out=Path('oracle_s2')
code=out/'code'
if not code.exists():shutil.copytree('speed6/code',code)
s=Path('speed6/code/accelerated.py').read_text().replace("action = 'none' if FIXED else","action = 'none' if STOP or FIXED else").replace("if reason=='M1_stop' or step==500: break","""if not STOP and (reason=='M1_stop' or step==500): STOP.append(step)
            if step%20==0 or STOP==[step]: SNAP[step]=best_flow.detach().clone()
            if step==500: break""")
(code/'accelerated.py').write_text(s)
sys.path.insert(0,str(code.resolve()))
from run_controls import *
import accelerated as ac
torch.set_num_threads(4)
torch.set_float32_matmul_precision('highest')
ac.WC,ac.WS=.05,.005
ac.FIXED=ac.FUSED=False
ac.BF=True
model=pickle.load(open('E_mlp.pkl','rb'))
rows=[];tr=[]
for i,r in enumerate(read(Path('refit/setup.json'))['test']):
 c=load(r,Path.cwd());c['modified']=True
 for seed in [42069,42070]:
    ac.SNAP={};ac.STOP=[]
    p,_,dec,_=ac.accelerated(c,'G3',seed,model)
    stop=ac.STOP[0]
    steps=list(ac.SNAP)
    pred=torch.stack(list(ac.SNAP.values())).cpu().numpy()
    assert np.array_equal(p,pred[-1]) and len(steps)>=25
    mask=c['score'];d=c['dynamic'][mask];ids=c['ids'][mask]
    e=np.linalg.norm(pred[:,mask]-c['gt'][mask],axis=-1).astype(float)
    assert np.isfinite(e).all() and d.any() and (~d).any()
    def choose(m):return int(e[:,m].mean(1).argmin())
    dyn,sta=choose(d),choose(~d)
    a=steps.index(stop);b=int(e.mean(1).argmin())
    cc=np.where(d,dyn,sta);dd=cc.copy()
    for j in np.unique(ids[d]):
        m=d&(ids==j);dd[m]=choose(m)
    prev=1e10
    for n,k in zip('ABCDE',[a,b,cc,dd,e.argmin(0)]):
        v=e[k,np.arange(len(d))]
        assert v.mean()<=prev+1e-8
        prev=v.mean()
        rows.append(dict(split=r['split'],key=r['key'],seed=seed,method=n,overall=v.mean(),dynamic=v[d].mean(),static=v[~d].mean(),stop=stop,frame=steps[b],dyn=steps[dyn],sta=steps[sta],dynamic_points=d.sum()))
    for t,v in zip(steps,e):tr.append(dict(key=r['key'],seed=seed,step=t,overall=v.mean(),dynamic=v[d].mean(),static=v[~d].mean()))
    del pred
 csvout(out/'rows.csv',rows);csvout(out/'trajectory.csv',tr)
 print(i+1,r['key'])
 del c
 gc.collect();torch.cuda.empty_cache()
print('COMPLETE')

from pathlib import Path
import sys,shutil,pickle,gc
out=Path('localrelax')
code=out/'code'
if not code.exists():shutil.copytree('speed6/code',code)
s=Path('speed6/code/accelerated.py').read_text().replace("action = 'none' if FIXED else","action = 'none' if STOP or FIXED else").replace("if reason=='M1_stop' or step==500: break","""if not STOP and (reason=='M1_stop' or step==500):
                STOP.append(step)
                SNAP[step]=best_flow.detach().clone()
                base.sync()
                STATS.append(time.perf_counter()-start)
                for mode in MODES:
                    tic=time.perf_counter()
                    res=freeze(mode,p,dt,step)
                    base.sync()
                    RESULTS[mode]=(res,time.perf_counter()-tic)
            if step%20==0 or STOP==[step]: SNAP[step]=best_flow.detach().clone()
            if STOP: break""")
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

params={'P2+':(.05,.10,.01),'M':(.075,.10,.01),'R':(.05,.15,.01),'C':(.05,.10,.015),'ALL':(.075,.15,.015),'ALL2':(.10,.20,.02)}
ac.MODES=['L6+S2',*params]
dump(out/'params.json',params)
def freeze(mode,p,dt,t):
 end=ac.SNAP[t]
 if mode=='L6+S2' or t<20 or (mode!='P1' and t<40):return None
 early=ac.SNAP[20]
 norm=lambda x:torch.linalg.vector_norm(x,dim=1)
 if mode=='P1':return norm(early)<.05
 mid=ac.SNAP[40]
 xy=torch.floor(p[:,:2]/2).long()
 _,idx,cnt=torch.unique(xy[:,0]*1024+xy[:,1],return_inverse=True,return_counts=True)
 perm=idx.argsort(stable=True)
 def mean(v):return torch.segment_reduce(v[perm],'mean',lengths=cnt,unsafe=True)
 M,R,C=params[mode]
 frozen=(cnt>=20)&(mean(norm(mid))<M)&(mean(dt.torch_bilinear_distance(p+mid))<R)&(mean(norm(mid-early))<C)
 if mode in params:frozen &= mean(norm(end))<=.15
 return frozen[idx]
ac.freeze=freeze
rows=[]
print(torch.cuda.get_device_name())
for i,r in enumerate(read(Path('refit/setup.json'))['test']):
 c=load(r,Path.cwd());c['modified']=True
 for seed in ([0,42069,42070] if i==0 else [42069,42070]):
    ac.SNAP={};ac.STOP=[];ac.STATS=[];ac.RESULTS={}
    p,_,dec,_=ac.accelerated(c,'G3',seed or 42069,model)
    if not seed:continue
    stop=ac.STOP[0];steps=list(ac.SNAP)
    pred=torch.stack(list(ac.SNAP.values())).cpu().numpy()
    assert np.array_equal(p,pred[-1]) and stop>=40
    mask=c['score'];d=c['dynamic'][mask]
    e=np.linalg.norm(pred[:,mask]-c['gt'][mask],axis=-1).astype(float)
    assert np.isfinite(e).all() and d.any() and (~d).any()
    oracle=np.where(d,e[:,d].mean(1).argmin(),e[:,~d].mean(1).argmin())
    for mode in ac.MODES:
        m,sec=ac.RESULTS.get(mode,(None,0))
        f=m.cpu().numpy()[mask] if m is not None else np.zeros(len(d),bool)
        if mode=='P2+':initial=f
        if mode in params:assert not (initial&~f).any()
        k=oracle if mode=='Oracle-C' else np.where(f,steps.index(20),steps.index(stop))
        v=e[k,np.arange(len(d))]
        rows.append(dict(split=r['split'],key=r['key'],seed=seed,method=mode,overall=v.mean(),dynamic=v[d].mean(),static=v[~d].mean(),stop=stop,shared_sec=ac.STATS[0],mask_ms=sec*1000,dyn_n=d.sum(),sta_n=(~d).sum(),dyn_frozen=f[d].sum(),sta_frozen=f[~d].sum()))
    del pred
 csvout(out/'rows.csv',rows)
 print(i+1,r['key'])
 del c
 gc.collect();torch.cuda.empty_cache()
print('COMPLETE')

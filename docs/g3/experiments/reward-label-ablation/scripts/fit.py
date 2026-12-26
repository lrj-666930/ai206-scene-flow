import json, pickle, hashlib, time, sys
from pathlib import Path
from rewards import states,np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import pandas as pd
D=Path('../g3-d1-v1')
read=lambda p:json.loads(p.read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
seeds=[42069,42070,42071]
T=Path('tables')
T.mkdir(exist_ok=True)

def collect(pilot):
    data=[]; stats=[]
    rows=pd.read_csv(D/'results/manifest.csv',dtype=str).to_dict('records')
    rows.extend(x for x in read(Path('../fastnsf_adaptive/results/split.json')) if x['split']=='val')
    for i,r in enumerate(rows[:3] if pilot else rows):
        key=r['key']
        root=Path('records')/key
        for audit in read(root/'verified.json'):
            seed=audit['seed']
            dec=read(root/f'{key}_{seed}_trajectory/decisions.json')
            valid=total=0
            for x,v,y in states(dec):
                total+=1
                if y is None: continue
                valid+=1
                data.append((i,key,seed,x['step'],x['features'],v,y))
            stats.append(dict(**audit,scene=r['scene'],split=r['split'],valid=valid,total=total))
    return data,pd.DataFrame(stats)

def diagnose(data):
    out=[]
    for i,key,seed,t,x,v,y in data:
        for j,h in enumerate([20,80,160]):
            dyn,fd,fs,bs=v[0]-v[j+1]
            tw=y[j,1]
            out.append(dict(group='original' if i<24 else 'extra' if i<120 else 'val',scene=key[:8],key=key,seed=seed,t=t,h=h,dyn=dyn,fd=fd,fs=fs,bs=bs,tw=tw,
                pos=dyn>0,high=dyn>.05,conflict=dyn>0 and tw<0,strong=dyn>.05 and tw<0,trade=fd>0 and min(fs,bs)<0,fd_up=fd>0,**{f'R{k}':u for k,u in enumerate(y[j])}))
    f=pd.DataFrame(out)
    f.to_csv(T/'states.csv',index=False)
    d1=f[f.group!='val'].assign(group='D1')
    f=pd.concat([f,d1])
    for level,keys in [('record',[]),('trajectory',['scene','key','seed']),('scene',['scene'])]:
        tab=[]
        for k,g in f.groupby(['group','h']+keys):
            row=dict(zip(['group','h']+keys,k))
            row.update(n=len(g),corr=g.dyn.corr(g.tw) if len(g)>1 else None)
            for field in ['pos','high','conflict','strong','trade','fd_up']:row[field]=g[field].sum()
            for field in ['dyn','fd','fs','bs','tw','R3','R4','R5']:
                row[field]=g[field].mean()
                for q in [.1,.5,.9]:row[field+str(q)]=g[field].quantile(q)
            tab.append(row)
        pd.DataFrame(tab).to_csv(T/(level+'.csv'),index=False)

def fit(data,pilot=False):
    models=Path('models' if not pilot else 'pilot')
    models.mkdir(exist_ok=True)
    info=[]
    for size,n in [('Original',24),('D1',120)][:1 if pilot else 2]:
        rows=[r for r in data if r[0]<n]
        X=np.array([r[4] for r in rows])
        Y=np.array([r[-1] for r in rows])
        assert X.shape==(len(Y),19) and Y.shape[1:]==(3,6)
        for j in range(6):
            for seed in seeds[:1 if pilot else 3]:
                name=f'{size}-R{j}-{seed}'
                file=models/(name+'.pkl')
                digest=sha(X.tobytes()+Y[:,:,j].tobytes())
                meta=file.with_suffix('.json')
                if not meta.exists():
                    model=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(32,16),max_iter=600,early_stopping=False,alpha=.1,random_state=seed))
                    start=time.perf_counter()
                    model.fit(X,Y[:,:,j])
                    secs=time.perf_counter()-start
                    score=model.predict(X)[:,2]
                    assert np.isfinite(score).all()
                    candidates=sorted(set([-.05,0.,.05]+np.quantile(score,np.linspace(0,1,101)).tolist()+[float(np.nextafter(score.min(),-np.inf))]))
                    file.write_bytes(pickle.dumps(model))
                    m=dict(name=name,seed=seed,n=len(X),seconds=secs,iterations=model[-1].n_iter_,sha256=sha(file.read_bytes()),data=digest,candidates=candidates,params=model[-1].get_params(),loss=model[-1].loss_curve_)
                    meta.write_text(json.dumps(m,default=float))
                m=read(meta)
                assert m['data']==digest and m['sha256']==sha(file.read_bytes())
                info.append({k:v for k,v in m.items() if k not in ['params','loss','candidates']})
    print('fit',len(info),len(data))
    if not pilot:pd.DataFrame(info).to_csv(T/'models.csv',index=False)

if __name__=='__main__':
    pilot='pilot' in sys.argv
    data,audit=collect(pilot)
    if not pilot:
        assert len(audit)==256
        audit.to_csv(T/'audit.csv',index=False)
        diagnose(data)
        assert len(read(Path('manifest.json')))==105
    fit(data,pilot)

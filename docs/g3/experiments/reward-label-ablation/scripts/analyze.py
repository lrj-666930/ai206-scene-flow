"""Recompute official scores, evaluate all controllers on common states."""
from fit import *
import h5py, torch
from collections import defaultdict
from rewards import rewards
np.NaN=np.nan
from src.utils.eval_metric import OfficialMetrics,evaluate_leaderboard,evaluate_leaderboard_v2
torch.set_num_threads(1)

def official(h,r,p):
    g=h[r['a']]
    with np.load(p) as z:
        idx=z['idx']
        flow=z['p']
    assert sha(flow.tobytes())==p.stem
    x=g['lidar'][:,:3].astype('f4')
    e=g['ego_motion'][:]
    gt=g['flow'][:]
    valid=g['flow_is_valid'][:].reshape(-1).astype(bool)
    source=~g['ground_mask'][:].reshape(-1).astype(bool)&np.isfinite(x).all(1)&(np.abs(x)<=[51.2,51.2,3]).all(1)
    np.testing.assert_array_equal(idx,np.flatnonzero(source))
    mask=(valid&g['eval_mask'][:].ravel().astype(bool)&np.isfinite(gt).all(1)&(np.linalg.norm(x[:,:2],axis=1)<=35))[idx]
    ids=idx[mask]
    rigid=x[idx]@e[:3,:3].T+e[:3,3]-x[idx]
    inputs=tuple(map(torch.from_numpy,(flow[mask]+rigid[mask],rigid[mask],x[ids],gt[ids],valid[ids],g['flow_category_indices'][:].ravel()[ids])))
    return evaluate_leaderboard(*inputs),evaluate_leaderboard_v2(*inputs)

def policy(name):
    if name=='G3': f=Path('../fastnsf_adaptive/results/E_mlp.pkl')
    elif '-R' in name:f=Path('models')/(name+'.pkl')
    else:f=D/(name+'.pkl')
    return pickle.loads(f.read_bytes())

def quality(path,z,clf):
    j=int(z['name'].split('-R')[1][0]) if '-R' in z['name'] else 0
    for x,f in zip(path,path[1:]):
        if x['x'] is None or f['t']-x['t']!=160:continue
        fields=['dynamic','fd','fs','bs']
        y=rewards([x[k] for k in fields],[f[k] for k in fields])
        pred=clf.predict(np.array([x['x']]))[0,2]
        yield dict(t=x['t'],pred=pred,target=y[j],gain=y[1],positive=y[1]>0,keep=pred>z['threshold'])

def metrics(g):
    t=g.seconds
    return dict(**{k:g[k].mean() for k in ['overall','dynamic','fd','fs','bs','tw','steps','count']},
            n=len(g),mean_s=t.mean(),median_s=t.median(),p95_s=t.quantile(.95),
            continued=(g['count']>0).sum(),trigger=(g['count']>0).mean(),cap=(g.steps==500).mean(),
            recoverable=g.recoverable.sum(),rescued=g.rescued.sum(),rescue=g.rescued.sum()/g.recoverable.sum() if g.recoverable.sum() else np.nan)

def decisions(q):
    tp=(q.positive&q.keep).sum()
    fp=(~q.positive&q.keep).sum()
    fn=(q.positive&~q.keep).sum()
    div=lambda a,b:a/b if b else np.nan
    return dict(states=len(q),mae=(q.pred-q.target).abs().mean(),corr=q.pred.corr(q.target),tp=tp,fp=fp,fn=fn,stops=(~q.keep).sum(),adds=q.keep.sum(),
        false_stop=div(fn,(~q.keep).sum()),wasted=div(fp,q.keep.sum()),precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn))

def analyze(partial=False):
    archive={}; policies={}; rows=[]; qrows=[]
    for r in read(Path('manifest.json')):
        folder=Path('test')/r['key']
        if r['split']=='val' or (partial and not (folder/'verified.json').exists()):continue
        check=read(folder/'verified.json')
        with h5py.File(r['path']) as h:
            for seed in seeds[:2]:
                root=folder/str(seed)
                path=read(root/'path.json')['path']
                records=[read(p) for p in root.glob('*.json') if p.name!='path.json']
                assert len(records)*2==check['n']
                a,b=[next(z['dynamic'] for z in records if z['name']==k) for k in ['A_CG','B500_CG']]
                possible=a>.2 and b<=.2 and a-b>=.1
                for z in records:
                    assert z['dt']==check['dt']
                    f=root/(z['flow']+'.npz')
                    if f not in archive:archive[f]=official(h,r,f)
                    for k in ['fd','fs','bs']:
                        assert abs(z[k]-archive[f][0]['EPE_'+k.upper()])<1e-6
                    name=z['name']
                    z.pop('actions')
                    z.update(recoverable=possible,rescued=possible and z['dynamic']<=.2 and a-z['dynamic']>=.1,file=str(f))
                    modes=['frozen'] if z['mode']=='frozen' else list(z['mode'])
                    for mode in modes:
                        rows.append(dict(z,mode=mode))
                        if name.endswith('_CG'):continue
                        if name not in policies:policies[name]=policy(name)
                        for item in quality(path,z,policies[name]):
                            qrows.append(dict(split=r['split'],name=name,mode=mode,key=r['key'],seed=seed,**item))
        print('scored',r['key'],flush=True)
    df=pd.DataFrame(rows)
    q=pd.DataFrame(qrows)
    df.to_csv(T/'online.csv',index=False)
    q.to_csv(T/'common.csv',index=False)
    for cols,filename in [(['split','name','mode'],'scores'),(['split','name','mode','scene'],'scenes')]:
        table=[]
        for key,g in df.groupby(cols):
            obj=OfficialMetrics()
            for file in g.file:obj.step(*archive[Path(file)])
            obj.normalize()
            row=dict(zip(cols,key),**metrics(g),bnepe=obj.bucketed['Mean']['Dynamic'])
            assert abs(row['tw']-obj.epe_3way['Three-way'])<1e-6
            if filename=='scores':
                part=q[(q.split==key[0])&(q.name==key[1])&(q['mode']==key[2])]
                if len(part):row.update(decisions(part))
            table.append(row)
        frame=pd.DataFrame(table)
        frame['model']=frame.name.str.replace(r'-420(69|70|71)$','',regex=True)
        frame.to_csv(T/(filename+'.csv'),index=False)
        if filename=='scores':
            summary=frame.groupby(['split','model','mode'])[list(frame.select_dtypes('number'))].agg(['mean','std'])
            summary.columns=['_'.join(x) for x in summary.columns]
            summary.to_csv(T/'summary.csv')
        else:
            rng=np.random.default_rng(42069)
            paired=[]
            for (split,mode),g in frame.groupby(['split','mode']):
                if mode=='frozen':continue
                for metric in ['tw','fd','overall','mean_s','bs','fs']:
                    tab=g.pivot_table(index='scene',columns='model',values=metric)
                    for name in tab:
                        d=(tab[name]-tab[name.split('-')[0]+'-R0']).values
                        ci=np.quantile(rng.choice(d,(10000,len(d))).mean(1),[.025,.975])
                        paired.append(dict(split=split,mode=mode,metric=metric,name=name,delta=d.mean(),lo=ci[0],hi=ci[1],improved=(d<0).sum(),n=len(d)))
            pd.DataFrame(paired).to_csv(T/'bootstrap.csv',index=False)
if __name__=='__main__':analyze('partial' in sys.argv)

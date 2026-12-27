"""GT is only consumed after the single trajectory returns."""
import numpy as np
from itertools import combinations

def mean(x):
    return float(np.mean(x)) if len(x) else None

def solve(candidates,stop,gt,dyn,ids,full=False):
    times=np.asarray(sorted(candidates))
    assert len(gt)>0 and len(gt)==len(dyn)==len(ids) and stop in candidates
    arr=np.stack([candidates[t] for t in times])
    assert arr.shape==(len(times),len(gt),3) and np.isfinite(arr).all()
    errors=np.stack([np.linalg.norm(p.astype(float)-gt,axis=1) for p in arr])
    assert np.isfinite(errors).all()
    a=int(np.searchsorted(times,stop))
    b=int(errors.mean(1).argmin())
    choices=np.full((5,len(gt)),b,dtype=np.int16)
    choices[0]=a
    curves={'all':errors.mean(1)}
    info=dict(t_B=int(times[b]),distinct=len({hash(p.tobytes()) for p in arr}),n=len(gt),nd=int(dyn.sum()))
    for key,mask in [('dyn',dyn),('static',~dyn)]:
        info['t_'+key]=None
        if mask.any():
            curves[key]=errors[:,mask].mean(1)
            k=curves[key].argmin()
            choices[2:4,mask]=k
            info['t_'+key]=int(times[k])
    objs=[]
    labels=np.where(ids>0,ids,0)
    for i in np.unique(labels[dyn]):
        ix=np.flatnonzero(dyn&(labels==i))
        y=errors[:,ix].mean(1)
        j=int(y.argmin())
        choices[3,ix]=j
        if full:
            curves[str(i)]=y
            objs.append(dict(instance=int(i),points=len(ix),motion=mean(np.linalg.norm(gt[ix],axis=1)),t=int(times[j]),A=y[a],B=y[b],C=y[choices[2,ix[0]]],D=y[j],gain=y[b]-y[j],extra=y[choices[2,ix[0]]]-y[j]))
    choices[4]=errors.argmin(0)
    ii=np.arange(len(gt))
    pred={};scores={}
    for j,name in enumerate('ABCDE'):
        er=errors[choices[j],ii]
        scores[name]=dict(overall=mean(er),dynamic=mean(er[dyn]),static=mean(er[~dyn]))
        pred[name]=arr[choices[j],ii]
    v=[x['overall'] for x in scores.values()]
    assert np.max(np.diff(v))<=1e-10,v
    if full:
        objects=[x for x in objs if x['instance']>0]
        ts=[x['t'] for x in objects]
        info.update(objects=len(ts),sd=np.std(ts,ddof=1) if len(ts)>1 else None,span=int(np.ptp(ts)) if len(ts)>1 else None)
        for mm in [1,5]:
            sets=[]
            for o in objects:
                y=curves[str(o['instance'])]
                near=set(map(int,times[y<=y.min()+mm/1000]))
                o['near'+str(mm)]='|'.join(map(str,sorted(near)))
                sets.append(near)
            pairs=list(combinations(sets,2))
            info['overlap'+str(mm)]=mean([bool(u&v) for u,v in pairs])
            info['iou'+str(mm)]=mean([len(u&v)/len(u|v) for u,v in pairs])
    return scores,info,pred,objs,curves,times[choices[4]]

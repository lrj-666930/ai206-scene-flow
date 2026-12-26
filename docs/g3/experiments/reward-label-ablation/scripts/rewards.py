import numpy as np

def rewards(current, future):
    """Inputs (..., 4) dynamic, FD, FS, BS. Missing values exclude the whole state."""
    d=np.asarray(current,float)-np.asarray(future,float)
    if d.shape[-1]!=4 or not np.isfinite(d).all():
        raise ValueError('Incomplete state')
    dyn,fd,fs,bs=np.moveaxis(d,-1,0)
    cost=np.maximum(-fs,0)+np.maximum(-bs,0)
    return np.stack([dyn,(fd+fs+bs)/3,fd,fd-.5*cost,fd-cost,fd-2*cost],axis=-1)

def states(dec):
    lookup={x['step']:x for x in dec}
    assert len(lookup)==len(dec)
    for t,x in lookup.items():
        if t+160>500: continue
        checkpoints=[lookup[t+h] for h in (0,20,80,160)]
        values=np.array([[v['epe_dynamic'],*v['classes']] for v in checkpoints],float)
        yield x,values,rewards(values[0],values[1:]) if np.isfinite(values).all() else None

from pathlib import Path
import json,pickle
from accelerated import accelerated,base,np
from engine import run
def clean(ds):
    return [{k:v for k,v in d.items() if k!='seconds'} for d in ds]
def compare(ref,candidate):
    a,m,d,_=ref
    b,n,f,_=candidate
    return dict(same_flow=bool(np.array_equal(a,b)),max_diff=float(np.max(np.abs(a-b))),
                same_metrics=all(m[k]==n[k] for k in ['updates','steps','reason','best_loss','best_step','base_stop']),
                same_decisions=clean(d)==clean(f))
if __name__=='__main__':
    source=Path('/root/autodl-tmp/fastnsf_adaptive/results')
    model=pickle.load((source/'E_mlp.pkl').open('rb'))
    r=next(x for x in json.loads(Path('split_original.json').read_text()) if x['split']=='val')
    r['path']=source.parent/'data'/(r['scene']+'.h5')
    c=base.load_pair(r);base.prepare_dt(c,source)
    ref=run(c,'M1',42069,None,policy=model)
    print('reference',ref[1]['steps'],ref[1]['total_seconds'])
    for n in ['G3','G2','G1']:
        result=accelerated(c,n,42069,model)
        print(n,result[1],compare(ref,result))

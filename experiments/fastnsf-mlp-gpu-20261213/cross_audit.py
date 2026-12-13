from pathlib import Path
import json,numpy as np
home=Path(__file__).resolve().parent
now=home/'results'
old=home.parent/'fastnsf_mlp_threshold_20261213/results'
def read(p):return json.loads(p.read_text(encoding='utf8'))
assert read(now/'progress.json')['state']=='complete'
counts={'M1':0,'A':0,'B500':0}
for p in sorted((now/'runs').glob('*/metrics.json')):
    row=read(p)
    name=row['model']
    if name not in counts or row['repeat']!=0:continue
    prev=old/'runs'/row['run_id'].replace('_M1_', '_M1_160_t05_')
    ref=read(prev/'metrics.json')
    with np.load(prev/'prediction.npz') as x,np.load(p.parent/'prediction.npz') as y:
        assert all(np.array_equal(x[f],y[f]) for f in ('residual_flow','source_indices','best_step'))
    assert all(ref[k]==row[k] for k in ['steps','best_loss','best_step','epe_dynamic'])
    counts[name]+=1
assert all(n==62 for n in counts.values())
msg=dict(pointwise_identical=counts,previous_batch='fastnsf_mlp_threshold_20261213',previous_times_used=False)
(home/'cross_audit.json').write_text(json.dumps(msg,indent=2))
print(msg)

from pathlib import Path
import json
import numpy as np
here=Path(__file__).resolve().parent
r=here/'results'
old=here.parent/'fastnsf_mlp_budget_20261212/results'
def read(p):return json.loads(p.read_text())
def load(p):
    with np.load(p/'prediction.npz') as f:
        return f['source_indices'],f['residual_flow'],int(f['best_step'])
assert read(r/'progress.json')['state']=='complete'
rows=[read(p) for p in sorted((r/'runs').glob('*/metrics.json'))]
checks=0; references=0; by_step={}
for m in rows:
    sub=r/'runs'/m['run_id']
    stepkey=(m['key'],m['seed'],m['steps'])
    if stepkey not in by_step:by_step[stepkey]=sub
    targets=[]
    if by_step[stepkey]!=sub:targets.append(by_step[stepkey])
    if m['model'] in ('A','B500','M1_160_t05','M1_160_80_t05'):
        targets.append(old/'runs'/m['run_id'].replace('_t05_','_'))
        references+=1
    if not targets: continue
    a,b,c=load(sub)
    for dest in targets:
        d,e,f=load(dest)
        assert read(dest/'metrics.json')['steps']==m['steps'] and c==f and np.array_equal(a,d) and np.array_equal(b,e),str(sub)
        checks+=1
assert references==248 and len(rows)==620
answer={'baseline_cross_batch_pointwise_matches':references,'within_batch_equal_step_pointwise_matches':checks-references,'all_passed':True,'n_runs':len(rows),'old_times_used':False}
(here/'cross_audit.json').write_text(json.dumps(answer,indent=2))
print(answer)

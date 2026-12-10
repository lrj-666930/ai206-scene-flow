"""Audit split leakage, actual checkpoint targets, and trajectory equivalence."""
import argparse,json,csv
from pathlib import Path
import numpy as np

def main():
 ap=argparse.ArgumentParser();ap.add_argument('results',type=Path);a=ap.parse_args();r=a.results
 rows=json.loads((r/'split.json').read_text());scenes={s:{x['scene'] for x in rows if x['split']==s} for s in ['train','val','test']}
 checks=[];failures=[]
 def check(name,ok,detail=''):
  checks.append(dict(check=name,passed=bool(ok),detail=detail))
  if not ok:failures.append(name)
 check('scenes_disjoint',all(not scenes[a]&scenes[b] for a,b in [('train','val'),('train','test'),('val','test')]),str(scenes))
 samples=json.loads((r/'training_samples.json').read_text())
 check('no_test_labels_in_training',all(x['split'] in ['train','val'] for x in samples))
 check('exact_future_checkpoint_steps',all(x['future_steps']==[x['step']+h for h in [20,80,160]] for x in samples))
 check('finite_features_and_labels',all(len(x['features'])==19 and np.isfinite(x['features']).all() and np.isfinite(x['gains']).all() for x in samples))
 paths=list((r/'runs').glob('*/metrics.json'));metrics=[json.loads(p.read_text()) for p in paths]
 for key,seed in sorted(set((x['key'],x['seed']) for x in metrics)):
  group=[x for x in metrics if x['key']==key and x['seed']==seed]
  check(f'initial_weights:{key}:{seed}',len({x['init_sha256'] for x in group})==1)
  check(f'fixed_DT:{key}:{seed}',len({x['dt_sha256'] for x in group})==1)
  aa=next((x for x in group if x['mode']=='A'),None)
  tr=next((x for x in group if x['mode']=='trajectory'),None)
  if aa and tr:
   check(f'first_stop:{key}:{seed}',aa['steps']==tr['base_stop'])
   tracepath=r/'runs'/f'{key}_{seed}_trajectory'/'trace.csv'
   with tracepath.open(encoding='utf-8-sig') as f:trace=list(csv.DictReader(f))
   snap=next((x for x in trace if int(x['step'])==aa['steps']),None)
   check(f'export_parity:{key}:{seed}',snap is not None and abs(float(snap['epe_all'])-aa['epe_all'])<1e-5)
  for m in group:
   if aa and m['mode'] not in ['A','trajectory']:
    check(f'baseline_stop_parity:{key}:{seed}:{m["mode"]}',m['base_stop']==aa['steps'])
 for p,m in zip(paths,metrics):
  pred=p.parent/'prediction.npz'
  if pred.exists():
   z=np.load(pred);check(f'finite_prediction:{p.parent.name}',np.isfinite(z['residual_flow']).all() and len(z['source_indices'])==len(z['residual_flow']))
 result=dict(passed=not failures,checks=len(checks),failures=failures,details=checks)
 (r/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='details'},indent=2))
 if failures:raise SystemExit(1)

if __name__=='__main__':main()

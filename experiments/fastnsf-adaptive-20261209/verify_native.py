"""Compare experimental A to the pinned, unmodified upstream optimize method."""
import argparse,ast,json,types
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from adaptive import classes,load_pair,prepare_dt,seedall,score,dump

class NoTimer:
 def __getitem__(self,index):return self
 def start(self,*a,**k):pass
 def stop(self,*a,**k):pass
 def print(self,*a,**k):pass

def main():
 ap=argparse.ArgumentParser();ap.add_argument('results',type=Path);a=ap.parse_args();r=a.results
 torch.set_num_threads(4);DT,Net,Early=classes();outcomes=[]
 rows=json.loads((r/'split.json').read_text())
 for row in [x for x in rows if x['a'] in ['315966113460081000','315966107460266000']]:
  c=load_pair(row);prepare_dt(c,r)
  class FixedDT(DT):
   def __init__(self,*args,**kwargs):
    super().__init__(*args,**kwargs);self.D=c['dt_ref']
  counts=[]
  class CountEarly(Early):
   def step(self,value):counts.append(float(value.detach()));return super().step(value)
  source=Path(__file__).parent/'upstream/fastnsf.py'
  node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='FastNSF')
  env=dict(torch=torch,nn=nn,DT=FixedDT,Neural_Prior=Net,EarlyStopping=CountEarly,dztimer=types.SimpleNamespace(Timing=NoTimer))
  exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),env)
  for seed in [42069,42070]:
   folder=r/'runs'/f'{row["key"]}_{seed}_A';met=json.loads((folder/'metrics.json').read_text())
   pred=np.load(folder/'prediction.npz')['residual_flow'];seedall(seed);counts.clear()
   model=env['FastNSF'](early_patience=10,itr_num=5000)
   native=model.optimize(dict(pc0=c['p'].unsqueeze(0),pc1=c['q'].unsqueeze(0)))['flow'].detach().squeeze(0).cpu().numpy()
   error=float(np.abs(native-pred).max());same_steps=len(counts)==met['steps']
   outcomes.append(dict(key=row['key'],seed=seed,max_absolute_component_difference_m=error,same_stop=same_steps,passed=error<1e-5 and same_steps))
  del c;torch.cuda.empty_cache()
 dump(r/'native_baseline_verification.json',outcomes);print(json.dumps(outcomes,indent=2))
 if not all(x['passed'] for x in outcomes):raise SystemExit(1)

if __name__=='__main__':main()

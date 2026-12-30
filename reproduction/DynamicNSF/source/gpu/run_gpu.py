"""Actual GPU execution comparison with one frozen M1; tables only."""
import argparse, csv, hashlib, importlib.metadata, json, os, pickle, random, sys, time, warnings, zipfile
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
import numpy as np
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
import baseline_adaptive as base
from engine import run

HERE=Path(__file__).resolve().parent
from accelerated import accelerated

MAIN=['M1','G1','G2','G3']
WINDOWS={name:dict(first_steps=160,later_steps=160,threshold_m=.05) for name in MAIN}
METHODS=['A','B500',*MAIN]
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)
def csvout(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
def mean(values):
    values=[v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None

class TimedPolicy:
    def __init__(self,model):self.model=model;self.calls=0;self.seconds=0.
    def predict(self,x):
        t=time.perf_counter();answer=self.model.predict(x)
        self.seconds+=time.perf_counter()-t;self.calls+=1
        return answer

def execute(c,name,seed,policy):
    method='A' if name=='A' else 'B' if name=='B500' else 'M1'
    timed=TimedPolicy(policy) if policy is not None else None
    base.sync()
    start = time.perf_counter()
    if name in ['G1','G2','G3']:
        pred,metric,decisions,trace=accelerated(c,name,seed,timed)
    else:
        pred,metric,decisions,trace=run(c,method,seed,None,config=WINDOWS.get(name,{}),policy=timed,
            reference_cap=5000 if name=='A' else 500)
        metric.update(graph_replays=0,capture_seconds=0.,backward_calls=metric['updates'])
    base.sync()
    metric['outer_seconds']=time.perf_counter()-start
    scores,objects=base.score(pred,c);metric.update(scores)
    if name in WINDOWS:
        for d in decisions:
            if d['action'] not in ('stop','continue'): continue
            assert d['threshold_m']==WINDOWS[name]['threshold_m']
            assert (d['action']=='continue')==(d['predicted_gain'][-1]>d['threshold_m'] and d['step']<500)
        metric['threshold_m']=WINDOWS[name]['threshold_m']
        continued=[d for d in decisions if d['action']=='continue']
        for index,d in enumerate(continued):
            expected=WINDOWS[name]['first_steps' if index==0 else 'later_steps']
            assert d['requested_steps']==expected
            assert d['deadline']==min(500,d['step']+expected)
            assert d['effective_steps']==d['deadline']-d['step']
        metric['decision_schedule_verified']=True
    metric.update(model=name,controller_calls=timed.calls if timed else 0,
        model_inference_seconds=timed.seconds if timed else 0.,
        first_window=WINDOWS.get(name,{}).get('first_steps'),later_window=WINDOWS.get(name,{}).get('later_steps'),
        accepted_budget=sum(d.get('effective_steps',0) for d in decisions if d['action']=='continue'),
        continued=any(d['action']=='continue' for d in decisions),
        continuation_decisions=sum(d['action']=='continue' for d in decisions))
    return pred,metric,decisions,objects

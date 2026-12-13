"""Actual GPU execution comparison with one frozen M1; tables only."""
import argparse, csv, hashlib, importlib.metadata, json, os, pickle, random, sys, time, warnings, zipfile
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0')
import numpy as np
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
import baseline_adaptive as base
from engine import run

HERE=Path(__file__).resolve().parent
from accelerated import accelerated
from check_gpu import compare,clean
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

def load_policies(source,out):
    # All four adaptive methods share exactly the same frozen 32/16 model and scaler.
    original=source/'E_mlp.pkl'
    assert sha(original)=='92364f21d68e47b24f6982cd81f74c4d734cc84bc95ca1484be0ffff0ab4142c'
    model=pickle.load(original.open('rb'))
    samples=read(source/'training_samples.json')
    validation=[s for s in samples if s['split']=='val']
    xv=np.asarray([s['features'] for s in validation]);yv=np.asarray([s['gains'] for s in validation])
    prediction=model.predict(xv)
    estimator=model.named_steps['mlpregressor']
    assert list(estimator.hidden_layer_sizes)==[32,16]
    modeldir=out/'models';modeldir.mkdir(exist_ok=True)
    records=[];policies={}
    for name in WINDOWS:
        (modeldir/(name+'.pkl')).write_bytes(original.read_bytes())
        policies[name]=model
        records.append(dict(model=name,hidden=[32,16],parameters=int(sum(a.size for a in estimator.coefs_+estimator.intercepts_)),
            training_seconds=0.,reused_baseline=True,validation_MAE=float(np.abs(prediction-yv).mean()),
            model_sha256=sha(original),schedule=WINDOWS[name]))
    dump(out/'training.json',records)
    dump(out/'training_provenance.json',dict(retrained=False,model_sha256=sha(original),
        samples_sha256=sha(source/'training_samples.json'),feature_names=base.FEATURES,
        training_scenes=sorted({s['scene'] for s in samples if s['split']=='train'}),
        validation_scenes=sorted({s['scene'] for s in samples if s['split']=='val'}),
        test_used_for_training_or_tuning=False,prediction_horizon_still_160=True))
    for _ in range(50):model.predict(xv[:1])
    t=time.perf_counter()
    for _ in range(2500):model.predict(xv[:1])
    us=(time.perf_counter()-t)/2500*1e6
    csvout(out/'inference_microbenchmark.csv',[dict(model=n,mean_inference_us=us,calls=2500,
        note='Same shared model; benchmark measured once, not independent per-schedule speed') for n in WINDOWS])
    return policies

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

def smoke(row,source,out,policies):
    c=base.load_pair(row);base.prepare_dt(c,source)
    run(c,'B',42069,None,reference_cap=3)
    checks=[]
    for seed in (42069,42070):
        ref=execute(c,'M1',seed,policies['M1'])
        for n in MAIN[1:]:
            new=execute(c,n,seed,policies[n])
            diff=compare(ref,new)
            checks.append(dict(seed=seed,method=n,**diff))
            dump(out/'equivalence_audit.json',checks)
            assert diff['same_flow'] and diff['same_decisions'] and diff['same_metrics'],checks[-1]
            assert n!='G3' or new[1]['graph_replays']==new[1]['steps']-3

def audit_execution(out):
    checks=[]
    records=[read(p) for p in sorted((out/'runs').glob('*/metrics.json'))]
    index={(r['key'],r['seed'],r['model'],r['repeat']):r for r in records}
    def data(r):
        d=out/'runs'/r['run_id']
        with np.load(d/'prediction.npz') as z:
            return z['residual_flow'],r,read(d/'decisions.json'),None
    for r in records:
        if r['model'] not in MAIN:continue
        ref=index[r['key'],r['seed'],'M1',0]
        diff=compare(data(ref),data(r))
        if r['model']=='G3':assert r['graph_replays']==r['steps']-3 and r['capture_seconds']>0
        checks.append(dict(run_id=r['run_id'],model=r['model'],**diff))
    csvout(out/'equivalence.csv',checks)
    dump(out/'execution_audit.json',dict(comparisons=len(checks),reference='M1 repeat 0',
        max_abs_difference=max(c['max_diff'] for c in checks),
        **{k:sum(c[k] for c in checks) for k in ('same_metrics','same_flow','same_decisions')}))

def summarize(out):
    records=[read(p) for p in sorted((out/'runs').glob('*/metrics.json'))]
    assert len(records)==620,len(records)
    lookup={(r['key'],r['seed'],r['repeat'],r['model']):r for r in records}
    groups=sorted({(r['key'],r['seed']) for r in records})
    references={}
    for key,seed in groups:
        aa=[lookup[(key,seed,rep,'A')]['epe_dynamic'] for rep in [0]]
        bb=[lookup[(key,seed,rep,'B500')]['epe_dynamic'] for rep in [0]]
        a,b=mean(aa),mean(bb)
        references[(key,seed)]=dict(a=a,b=b,normal=a<=.2,recoverable=a>.2 and b<=.2 and a-b>=.1)
    training={r['model']:r for r in read(out/'training.json')}
    micro={r['model']:r for r in csv.DictReader((out/'inference_microbenchmark.csv').open(encoding='utf-8-sig'))}
    summaries=[];outcomes=[]
    for name in METHODS:
        rows=[r for r in records if r['model']==name]
        assert len(rows)==(124 if name in MAIN else 62)
        rescued=rec=normal=extra=triggers=damaged=0
        for r in rows:
            ref=references[(r['key'],r['seed'])];matched=lookup[(r['key'],r['seed'],0,'A')]
            rescue=ref['recoverable'] and r['epe_dynamic']<=.2 and ref['a']-r['epe_dynamic']>=.1
            recover=ref['recoverable'];success=ref['normal'];added=r['steps']>matched['steps']
            rescued+=rescue;rec+=recover;normal+=success;extra+=success and added
            triggers+=success and r['continued'];damaged+=r['epe_dynamic']>ref['a']+.02
            outcomes.append(dict(run_id=r['run_id'],model=name,key=r['key'],seed=r['seed'],repeat=r['repeat'],
                A_epe=ref['a'],B500_epe=ref['b'],candidate_epe=r['epe_dynamic'],recoverable=recover,
                rescued=rescue,original_success=success,extra_iterations=added,controller_trigger=r['continued']))
        seconds=[r['total_seconds'] for r in rows]
        model=training.get(name,{})
        summary=dict(model=name,threshold_m=WINDOWS.get(name,{}).get('threshold_m'),later_steps=WINDOWS.get(name,{}).get('later_steps'),runs=len(rows),hidden='/'.join(map(str,model.get('hidden',[]))),parameters=model.get('parameters'),
            epe_dynamic=mean(r['epe_dynamic'] for r in rows),epe_all=mean(r['epe_all'] for r in rows),
            epe_static=mean(r['epe_static'] for r in rows),
            point_weighted_epe_dynamic=float(sum(r['epe_dynamic']*r['dynamic_points'] for r in rows)/sum(r['dynamic_points'] for r in rows)),
            outer_seconds=mean(r['outer_seconds'] for r in rows),capture_seconds=mean(r['capture_seconds'] for r in rows),graph_replays=mean(r['graph_replays'] for r in rows),mean_seconds=mean(seconds),p50_seconds=float(np.percentile(seconds,50)),p95_seconds=float(np.percentile(seconds,95)),
            mean_iterations=mean(r['steps'] for r in rows),recoverable_evaluations=rec,rescued_evaluations=rescued,
            rescue_rate=rescued/rec if rec else None,recoverable_pair_seeds=sum(v['recoverable'] for v in references.values()),
            normal_evaluations=normal,normal_extra_iterations_fraction=extra/normal if normal else None,
            normal_controller_trigger_fraction=triggers/normal if normal and name not in ['A','B500'] else None,
            trigger_rate=mean(r['continued'] for r in rows) if name not in ['A','B500'] else None,
            controller_calls_mean=mean(r['controller_calls'] for r in rows),
            model_inference_seconds_mean=mean(r['model_inference_seconds'] for r in rows),
            controller_seconds_mean=mean(r['controller_seconds'] for r in rows),
            training_seconds=model.get('training_seconds'),validation_MAE=model.get('validation_MAE'),
            standalone_inference_us=float(micro[name]['mean_inference_us']) if name in micro else None,
            worsened_vs_A_fraction=damaged/len(rows))
        summaries.append(summary)
    baseline=next(s for s in summaries if s['model']=='M1')
    for s in summaries:
        s['speedup_vs_archived_M1']=baseline['mean_seconds']/s['mean_seconds']
        s['dynamic_EPE_change_vs_archived_M1']=s['epe_dynamic']-baseline['epe_dynamic']
    csvout(out/'comparison.csv',summaries);csvout(out/'per_run.csv',records);csvout(out/'outcomes.csv',outcomes)
    # Paired time differences resampled by frame, retaining both seeds.
    paired=[];keys=sorted({r['key'] for r in records});rng=np.random.default_rng(42069)
    for name in METHODS:
        reference='M1'
        delta=np.array([mean(lookup[(key,s,rep if name in MAIN else 0,name)]['total_seconds']-lookup[(key,s,rep,reference)]['total_seconds'] for s in [42069,42070] for rep in [0,1]) for key in keys])
        draws=delta[rng.integers(0,len(delta),(5000,len(delta)))].mean(1)
        paired.append(dict(model=name,reference=reference,paired_mean_seconds_delta=float(delta.mean()),
            lower_95=float(np.quantile(draws,.025)),upper_95=float(np.quantile(draws,.975)),
            scope='descriptive frame bootstrap within one known test scene, not cross-scene uncertainty'))
    csvout(out/'paired_timing.csv',paired)
    return summaries

def audit_predictions(out,rows):
    records=[read(p) for p in sorted((out/'runs').glob('*/metrics.json'))]
    inputs={};hashes={};maximum=0.;repeats={};consistent=True
    import h5py
    for r in records:
        row=next(x for x in rows if x['key']==r['key']);folder=out/'runs'/r['run_id']
        with np.load(folder/'prediction.npz') as z:flow=z['residual_flow'];idx=z['source_indices'];step=int(z['best_step'])
        assert np.isfinite(flow).all() and flow.shape==(len(idx),3) and step==r['best_step']
        if row['key'] not in inputs:
            with h5py.File(row['path']) as h:
                a=h[row['a']];x=a['lidar'][:,:3].astype('float32');gt=a['flow'][:,:3].astype('float32')
                eg=a['ego_motion'][:].astype('float32');ground=a['ground_mask'][:].ravel().astype(bool)
                valid=a['flow_is_valid'][:].ravel().astype(bool)
                if 'eval_mask' in a:valid &= a['eval_mask'][:].ravel().astype(bool)
            source=~ground&np.isfinite(x).all(1)&((x>=[-51.2,-51.2,-3])&(x<=[51.2,51.2,3])).all(1)
            expected=np.flatnonzero(source);aligned=x[expected]@eg[:3,:3].T+eg[:3,3]
            residual=gt[expected]-(aligned-x[expected])
            score=valid[expected]&np.isfinite(gt[expected]).all(1)&(np.linalg.norm(x[expected,:2],axis=1)<=35)
            dynamic=np.linalg.norm(residual,axis=1)>=.05;inputs[row['key']]=(expected,residual,score,dynamic)
        expected,gt,score,dynamic=inputs[row['key']];assert np.array_equal(idx,expected)
        error=np.linalg.norm(flow-gt,axis=1)
        for target,mask in [('all',score),('dynamic',score&dynamic),('static',score&~dynamic)]:
            actual=float(error[mask].mean()) if mask.any() else None;stored=r['epe_'+target]
            if actual is None:assert stored is None
            else:maximum=max(maximum,abs(actual-stored));assert abs(actual-stored)<1e-5
        fingerprint=hashlib.sha256(flow.tobytes()).hexdigest();ident=(r['key'],r['seed'],r['model'])
        if ident in repeats:consistent &= repeats[ident]==fingerprint
        repeats[ident]=fingerprint;hashes[r['run_id']]=sha(folder/'prediction.npz')
    assert len(records)==620
    dump(out/'prediction_manifest.json',hashes)
    dump(out/'prediction_audit.json',dict(status='passed',predictions=620,full_source_indices=True,
        all_finite=True,all_GT_metrics_recomputed=True,max_cpu_gpu_EPE_difference_m=maximum,
        timing_repeats_adaptive=2,timing_repeats_reference=1,identical_repeated_flows=bool(consistent)))

def package(out):
    files=[]
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.suffix not in ['.npz','.zip'] and p.name!='prediction_manifest.json':files.append(p)
    archive=out.parent/'table_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,'results/'+p.relative_to(out).as_posix())
        z.write(out/'prediction_manifest.json','results/prediction_manifest.json')
        for p in sorted(HERE.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and 'artifacts' not in p.parts:z.write(p,'code/'+p.relative_to(HERE).as_posix())
    dump(out.parent/'table_results_checksum.json',dict(bytes=archive.stat().st_size,sha256=sha(archive),
        predictions='620 NPZ retained separately under remote results/runs; hash manifest included',
        no_figures_or_report=True))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required for measured results')
    protocol=read(HERE/'protocol.json');dump(out/'protocol.json',protocol)
    source_hash={p.relative_to(HERE).as_posix():sha(p) for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'artifacts' not in p.parts}
    stamp=out/'source_fingerprint.json'
    if stamp.exists():assert read(stamp)==source_hash,'Source changed; use a fresh output directory'
    dump(stamp,source_hash)
    rows=read(HERE/'split_original.json')
    for row in rows:row['path']=str((args.data/(row['scene']+'.h5')).resolve())
    assert all(Path(row['path']).exists() for row in rows)
    dump(out/'split_resolved.json',rows)
    dump(out/'environment.json',dict(gpu=torch.cuda.get_device_name(),vram_bytes=torch.cuda.get_device_properties(0).total_memory,
        python=sys.version,torch_cuda=torch.version.cuda,packages={n:importlib.metadata.version(n) for n in ['torch','numpy','scikit-learn','h5py','FastGeodis']}))
    training_samples=read(args.source/'training_samples.json')
    test_scenes={r['scene'] for r in rows if r['split']=='test'}
    assert not test_scenes&{s['scene'] for s in training_samples if s['split'] in ['train','val']}
    started=time.time();dump(out/'progress.json',dict(state='loading_frozen_policy',started_at=started))
    policies=load_policies(args.source,out)
    dump(out/'progress.json',dict(state='smoke_and_equivalence',started_at=started))
    smoke(next(r for r in rows if r['split']=='val'),args.source,out,policies)
    test=[r for r in rows if r['split']=='test'];assert len(test)==31
    completed=len(list((out/'runs').glob('*/metrics.json')))
    for row in test:
        c=base.load_pair(row);base.prepare_dt(c,args.source)
        run(c,'B',42069,None,reference_cap=3)  # Untimed per-pair warm-up.
        tasks=[(seed,repeat,name) for seed in [42069,42070] for name in METHODS for repeat in ([0,1] if name in MAIN else [0])]
        random.Random(int(row['a'])%100000).shuffle(tasks)
        for seed,repeat,name in tasks:
            run_id=f"{row['key']}_{seed}_{name}_r{repeat}";folder=out/'runs'/run_id
            if (folder/'metrics.json').exists():continue
            pred,met,decisions,objects=execute(c,name,seed,policies.get(name))
            met.update(repeat=repeat,run_id=run_id)
            folder.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(folder/'prediction.npz',residual_flow=pred,source_indices=c['indices'],best_step=met['best_step'])
            dump(folder/'decisions.json',decisions);csvout(folder/'objects.csv',objects)
            dump(folder/'metrics.json',met);completed+=1
            dump(out/'progress.json',dict(state='formal_running',completed=completed,total=620,started_at=started,
                updated_at=time.time(),last_run=run_id,last_seconds=met['total_seconds'],last_dynamic_EPE=met['epe_dynamic']))
            print(json.dumps(dict(completed=completed,**met),ensure_ascii=False),flush=True)
        del c
    dump(out/'progress.json',dict(state='independent_prediction_audit',completed=completed,total=620,started_at=started))
    audit_predictions(out,test);audit_execution(out);summary=summarize(out)
    dump(out/'progress.json',dict(state='complete',completed=620,total=620,started_at=started,finished_at=time.time()))
    package(out)
    print('COMPLETE',json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()

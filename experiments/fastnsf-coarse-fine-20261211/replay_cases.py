"""Reconstruct formal case trajectories at recorded steps; NEVER benchmark replay time."""
import argparse,csv,json,os,sys
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
CODE=Path(__file__).resolve().parent
OUT=args.out.resolve()
ROOT=OUT.parent
os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0')
sys.path.insert(0,str(CODE))
import numpy as np
import torch
import baseline_adaptive as base
from core import spatial_sample


def read(path):return json.loads(Path(path).read_text())


def reconstruct(c,row,formal):
    DT,Net,_=base.classes();base.seedall(row['seed'])
    p,q=c['p'],c['q']
    net=Net(filter_size=128,act_fn='relu',layer_size=8).to(base.DEVICE);net.init_weights()
    optimizer=torch.optim.Adam(net.parameters(),lr=.008,weight_decay=0)
    mn=torch.floor(torch.minimum(p.min(0).values,q.min(0).values)*10-1)/10
    mx=torch.ceil(torch.maximum(p.max(0).values,q.max(0).values)*10+1)/10
    dt=DT(q,mn,mx,10,base.DEVICE);dt.D=c['dt_ref']
    sampled,weights=p,None
    if row['method']=='CF':
        indices,w,_=spatial_sample(p.cpu().numpy(),row['config']['points'],row['seed']+100000)
        sampled=p[torch.tensor(indices,device=base.DEVICE)]
        weights=torch.tensor(w,dtype=p.dtype,device=base.DEVICE)
    best=float('inf');best_flow=None;best_step=0;coarse_count=0;snapshots=[]
    boundary=row['phase_boundary']
    for step in range(1,row['steps']+1):
        coarse=row['method']=='CF' and 1<step<(boundary or row['steps']+1)
        source=sampled if coarse else p
        optimizer.zero_grad()
        flow=net(source.unsqueeze(0)).squeeze(0)
        dist=dt.torch_bilinear_distance(source+flow)
        loss=(dist*weights).sum() if coarse else dist.mean()
        value=float(loss.detach())
        if not coarse and value<=best:
            best,best_flow,best_step=value,flow.detach().clone(),step
        if coarse:
            coarse_count+=1
            if coarse_count%20==0:
                with torch.no_grad():
                    full=net(p.unsqueeze(0)).squeeze(0)
                    full_loss=float(dt.torch_bilinear_distance(p+full).mean())
                    if full_loss<=best:best,best_flow,best_step=full_loss,full.clone(),step
        if step==1 or step%5==0 or step==row['steps'] or step==boundary:
            snapshots.append((dict(step=step,phase='coarse' if coarse else 'dense',
                optimization_loss=value,full_best_loss=best,best_step=best_step),best_flow.clone()))
        if step<=row['updates']:
            loss.backward();optimizer.step()
    prediction=best_flow.cpu().numpy()
    delta=float(np.max(np.abs(prediction-formal)))
    exact=bool(np.array_equal(prediction,formal))
    passed=bool(exact and best_step==row['best_step'])
    trace=[]
    for state,snapshot in snapshots:
        array=snapshot.cpu().numpy();scores,objects=base.score(array,c)
        trace.append(dict(state,predicted_motion=float(np.linalg.norm(array,axis=1).mean()),**scores,
            **{f'epe_vehicle_{k}':next((o['dynamic_epe'] for o in objects if o['instance']==k),None) for k in [81,52]}))
    del net,optimizer,dt,flow,dist,loss,best_flow,snapshots
    torch.cuda.empty_cache()
    return trace,dict(passed=passed,pointwise_exact=exact,max_abs_flow_difference_m=delta,
                      best_step_replayed=best_step,best_step_formal=row['best_step'])


scale=read(OUT/'data_inventory.json')['expected_scale']
assert len(list((OUT/'evaluate').glob('*/metrics.json')))==scale['formal_timed_runs']
assert len(list((OUT/'references').glob('*/metrics.json')))==scale['reference_runs']
cases=read(OUT/'case_manifest.json')['cases']
rows={r['key']:r for r in read(OUT/'split_resolved.json')}
all_formal=[read(p) for p in (OUT/'evaluate').glob('*/metrics.json')]
previous={}
if (OUT/'replay_audit.json').exists():
    try:previous={r['formal_run_id']:r for r in read(OUT/'replay_audit.json')['comparisons'] if r['passed']}
    except (ValueError,KeyError):previous={}
audit=[]
for case in cases:
    c=base.load_pair(rows[case['key']]);base.prepare_dt(c,OUT)
    selected=[r for r in all_formal if r['key']==case['key'] and r['seed']==42069 and r['repeat']==0 and r['budget']==1.]
    assert len(selected)==4
    for r in selected:
        target=OUT/'case_replays'/r['run_id']
        if r['run_id'] in previous and (target/'metrics.json').exists() and (target/'trace.csv').exists():
            audit.append(previous[r['run_id']]);print('REUSED_VERIFIED_TRACE',r['run_id'],flush=True);continue
        with np.load(OUT/'evaluate'/r['run_id']/'prediction.npz') as z:formal=z['residual_flow']
        trace,check=reconstruct(c,r,formal)
        check.update(key=r['key'],method=r['method'],seed=r['seed'],formal_run_id=r['run_id'])
        audit.append(check)
        target.mkdir(parents=True,exist_ok=True)
        base.csvout(target/'trace.csv',trace)
        base.dump(target/'decisions.json',read(OUT/'evaluate'/r['run_id']/'decisions.json'))
        base.dump(target/'metrics.json',dict(r,case_type=case['category'],replay=True,
            timing_source='original formal run, not replay',pointwise_exact=check['pointwise_exact']))
        base.dump(OUT/'replay_audit.json',dict(all_passed=all(x['passed'] for x in audit),comparisons=audit))
        print(json.dumps(check),flush=True)
        if not check['passed']:raise RuntimeError('Replay not pointwise identical; do not use as formal trace')
base.dump(OUT/'replay_audit.json',dict(all_passed=all(x['passed'] for x in audit),comparisons=audit))
print('FORMAL_CASE_REPLAYS_VERIFIED',len(audit),flush=True)
import zipfile
(ROOT/'delivery').mkdir(exist_ok=True)
with zipfile.ZipFile(ROOT/'delivery/case_replays.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in (OUT/'case_replays').rglob('*'):
        if p.is_file():z.write(p,'measurements/'+p.relative_to(OUT).as_posix())
    z.write(OUT/'replay_audit.json','measurements/replay_audit.json')

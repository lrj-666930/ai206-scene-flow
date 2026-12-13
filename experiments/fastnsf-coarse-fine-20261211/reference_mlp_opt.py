"""Measured MLP controller optimizations; all inference features are GT-free.

M0: exact archived controller, M1: skip committed probes, M2: batch probes,
M3: validation-selected multi-horizon budgets, M4: smaller budget MLP.
"""
import argparse, csv, hashlib, json, os, pickle, random, time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import numpy as np
import torch
import baseline_adaptive as base

ROOT = Path(__file__).resolve().parent
MODES = ['A', 'B', 'M0', 'M1', 'M2', 'M3', 'M4']
HORIZONS = np.array([20, 80, 160])


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


class BatchObserver(base.Observer):
    """Identical point groups, shifts, reductions and feature order; one DT query."""
    @torch.no_grad()
    def extract(self, p, flow, dist, dt, losses, it, probe=True):
        sample = flow[self.idx]
        norm = sample.norm(dim=1)
        change = 0. if self.previous is None else float((sample-self.previous).norm(dim=1).mean())
        self.previous = sample.clone()
        # Keep original reductions to avoid changing feature semantics.
        gd = torch.stack([dist[g].mean() for g in self.groups])
        gf = torch.stack([flow[g].norm(dim=1).mean() for g in self.groups])
        recent = np.array(losses[-10:])
        gain = ratio = scale = direction = 0.
        if probe and len(self.groups):
            top = torch.topk(gd, min(8, len(gd))).indices.tolist()
            shifts = torch.tensor([[s*dx, s*dy, 0] for s in [.1, .5]
                                  for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]], device=base.DEVICE)
            chunks = []
            for j in top:
                y = p[self.groups[j]] + flow[self.groups[j]]
                chunks.append((y[None]+shifts[:,None]).reshape(-1,3))
            distances = dt.torch_bilinear_distance(torch.cat(chunks, dim=0))
            probes = []
            offset = 0
            for j, chunk in zip(top, chunks):
                n = len(chunk)
                values = distances[offset:offset+n].reshape(8,-1).mean(1)
                offset += n
                best = int(values.argmin())
                improve = float(gd[j]-values[best])
                probes.append((improve, improve/(float(gd[j])+1e-6), .1 if best<4 else .5, best%4))
            gain, ratio, scale, direction = max(probes, key=lambda x:x[0])
        return np.asarray([
            it, losses[-1], float(recent[0]-recent[-1]), float(recent.std()),
            float(dist[self.idx].mean()), float(torch.quantile(dist[self.idx],.9)),
            float(norm.mean()), float(torch.quantile(norm,.9)), change,
            float(gd.max()), float(torch.quantile(gd,.9)), float(gf.min()), float(gf.median()),
            float(np.log1p(len(p))), float(np.log1p(len(self.groups))), gain, ratio, scale, direction
        ], dtype=np.float64)


def choose_budget(pred, penalty, minimum):
    """Predicted exported EPE gain minus a compute cost; stop is utility zero."""
    utility = np.asarray(pred) - penalty * HORIZONS/160.
    utility = np.where(HORIZONS >= minimum, utility, -np.inf)
    j = int(np.argmax(utility))
    # Disallowed budgets are represented by JSON null in decision logs.
    logged=[float(v) if np.isfinite(v) else None for v in utility]
    return (int(HORIZONS[j]) if utility[j] > 0 else 0), logged


def run(c, mode, seed, out, policy=None, config=None, cap=500, predict=True, profile=False):
    config = config or {}
    if mode in ['A','B','M0']:
        original_mode = 'E_mlp' if mode=='M0' else mode
        row, decisions, trace = base.run(c, original_mode, seed, out, cap=cap,
            policy=policy, threshold=config.get('threshold', .05), predict=predict, profile=profile)
        src = out/'runs'/f'{row["key"]}_{seed}_{original_mode}'
        dst = out/'runs'/f'{row["key"]}_{seed}_{mode}'
        if src != dst:
            src.rename(dst)
        row['mode'] = mode
        base.dump(dst/'metrics.json', row)
        return row, decisions, trace
    DT, Net, Early = base.classes()
    base.seedall(seed)
    p, q = c['p'], c['q']
    base.sync(); start = time.perf_counter()
    net = Net(filter_size=128, act_fn='relu', layer_size=8).to(base.DEVICE); net.init_weights()
    optimizer = torch.optim.Adam(net.parameters(), lr=.008, weight_decay=0)
    mn = torch.floor(torch.minimum(p.min(0).values,q.min(0).values)*10-1)/10
    mx = torch.ceil(torch.maximum(p.max(0).values,q.max(0).values)*10+1)/10
    dt = DT(q,mn,mx,10,base.DEVICE)
    dt.D = c['dt_ref']
    base.sync(); setup = time.perf_counter()-start
    init_hash = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in net.state_dict().values())).hexdigest()
    dt_hash = hashlib.sha256(dt.D.detach().cpu().numpy().tobytes()).hexdigest()
    early = Early(patience=10,min_delta=5e-5)
    losses=[]; best=float('inf'); best_flow=None; best_step=0
    observer=None; decisions=[]; trace=[]; check_time=0.; feature_time=0.; policy_time=0.
    base_stop=None; deadline=0; last_check=0; previous_sample=None
    check_count=full_checks=skipped_checks=0
    base.sync(); loop_start=time.perf_counter()
    for step in range(1,cap+1):
        optimizer.zero_grad(); flow=net(p.unsqueeze(0)).squeeze(0)
        dist=dt.torch_bilinear_distance(p+flow); loss=dist.mean()
        value=float(loss.detach()); losses.append(value)
        if not np.isfinite(value): raise RuntimeError('Nonfinite optimization loss')
        if value<=best:
            best=value; best_flow=flow.detach().clone(); best_step=step
        stop=early.step(loss.detach())
        if stop and base_stop is None: base_stop=step
        at_check=(stop and deadline==0) or (deadline>0 and step>=last_check+20)
        # Budgets are multiples of 20, so the feature history retains its original interval.
        if profile and (step%10==0 or at_check or step==cap):
            met,objs=base.score(best_flow.cpu().numpy(),c)
            vehicle={f'epe_vehicle_{i}':next((ob['dynamic_epe'] for ob in objs if ob['instance']==i),None)
                     for i in [81,52]}
            trace.append(dict(step=step,best_step=best_step,loss=value,best_loss=best,
                motion=float(best_flow.norm(dim=1).mean()),**met,**vehicle))
        if at_check:
            base.sync(); t=time.perf_counter(); check_count+=1
            if observer is None:
                observer=(base.Observer if mode=='M1' else BatchObserver)(p)
                observer.previous=previous_sample
            if step<deadline:
                # Original extract updated this history at every committed check.
                # Preserve precisely that update; skip statistics/probes that cannot affect an action.
                observer.previous=flow.detach()[observer.idx].clone()
                skipped_checks+=1
                decisions.append(dict(step=step,action='committed_continue',deadline=deadline,
                                      full_features=False))
                last_check=step
            else:
                tfeat=time.perf_counter()
                feat=observer.extract(p,flow.detach(),dist.detach(),dt,losses,step,True)
                feature_time+=time.perf_counter()-tfeat; full_checks+=1
                tp=time.perf_counter()
                estimate=np.asarray(policy.predict(feat.reshape(1,-1)))[0].reshape(-1)
                if mode in ['M1','M2']:
                    budget=160 if estimate[-1]>config.get('threshold',.05) else 0
                    utility=None
                else:
                    budget,utility=choose_budget(estimate,config['penalty'],config['minimum'])
                policy_time+=time.perf_counter()-tp
                if step>=cap: budget=0
                decisions.append(dict(step=step,action='continue' if budget else 'stop',
                    requested_budget=budget,effective_budget=min(budget,cap-step),
                    predicted_gain=estimate.tolist(),utility=utility,features=feat.tolist(),full_features=True))
                last_check=step
                if budget:
                    deadline=min(cap,step+budget)
                    early=Early(patience=10,min_delta=5e-5)
                else:
                    base.sync(); check_time+=time.perf_counter()-t; break
            base.sync(); check_time+=time.perf_counter()-t
        if step%10==0:
            idx=torch.linspace(0,len(p)-1,min(2048,len(p)),device=base.DEVICE).long()
            previous_sample=flow.detach()[idx].clone()
        if step==cap: break
        loss.backward(); optimizer.step()
    base.sync(); loop_time=time.perf_counter()-loop_start
    prediction=best_flow.cpu().numpy(); metrics,objects=base.score(prediction,c)
    row=dict(key=c['row']['key'],scene=c['row']['scene'],split=c['row']['split'],mode=mode,seed=seed,
        steps=step,best_step=best_step,base_stop=base_stop,total_seconds=setup+loop_time,setup_seconds=setup,
        loop_seconds=loop_time,check_seconds=check_time,feature_seconds=feature_time,policy_seconds=policy_time,
        checks=check_count,full_checks=full_checks,skipped_checks=skipped_checks,profile=profile,
        init_sha256=init_hash,dt_sha256=dt_hash,**metrics)
    folder=out/'runs'/f'{row["key"]}_{seed}_{mode}'; folder.mkdir(parents=True,exist_ok=True)
    base.dump(folder/'metrics.json',row); base.dump(folder/'decisions.json',decisions)
    base.csvout(folder/'trace.csv',trace); base.csvout(folder/'objects.csv',objects)
    if predict:
        np.savez_compressed(folder/'prediction.npz',residual_flow=prediction,source_indices=c['indices'],best_step=best_step)
    del net,optimizer,dt,flow,dist,loss,best_flow
    torch.cuda.empty_cache()
    return row,decisions,trace


def train(source,out):
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    samples=read(source/'training_samples.json')
    tr=[s for s in samples if s['split']=='train']; va=[s for s in samples if s['split']=='val']
    assert not ({s['scene'] for s in tr} & {s['scene'] for s in va})
    X=np.asarray([s['features'] for s in tr]); y=np.asarray([s['gains'] for s in tr])
    xv=np.asarray([s['features'] for s in va]); yv=np.asarray([s['gains'] for s in va])
    old=pickle.load((source/'E_mlp.pkl').open('rb'))
    metadata=next(m for m in read(source/'models.json') if m['model']=='E_mlp')
    pickle.dump(old,(out/'M0.pkl').open('wb'))
    configs={'M0':{'threshold':metadata['threshold']},'M1':{'threshold':metadata['threshold']},
             'M2':{'threshold':metadata['threshold']}}
    records=[]
    for name,hidden in [('M3',(32,16)),('M4',(16,8))]:
        if name=='M3': model=old; seconds=0.; reused=True
        else:
            model=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=hidden,max_iter=600,
                early_stopping=False,alpha=.1,random_state=42069))
            t=time.perf_counter(); model.fit(X,y); seconds=time.perf_counter()-t; reused=False
        pred=model.predict(xv)
        pickle.dump(model,(out/f'{name}.pkl').open('wb'))
        configs[name]={'penalty':.03,'minimum':20}
        records.append(dict(model=name,hidden=list(hidden),training_seconds=seconds,reused_baseline=reused,
            train_samples=len(tr),val_samples=len(va),validation_mae=float(np.abs(pred-yv).mean())))
    base.dump(out/'models.json',records); base.dump(out/'configs_initial.json',configs)
    base.dump(out/'feature_schema.json',read(source/'feature_schema.json'))
    base.dump(out/'training_provenance.json',dict(source=str(source),train_scenes=sorted({s['scene'] for s in tr}),
        val_scenes=sorted({s['scene'] for s in va}),samples_sha256=hashlib.sha256((source/'training_samples.json').read_bytes()).hexdigest(),
        labels='exported current dynamic EPE minus exported future EPE at 20/80/160 steps; include negative gains',
        no_test_selection=True,random_seed=42069))


def load_policy(out,mode):
    name='M0' if mode in ['M0','M1','M2'] else mode
    return pickle.load((out/f'{name}.pkl').open('rb')) if mode not in ['A','B'] else None


def rows_for(source,split):
    rows=read(source/'split.json')
    return [r for r in rows if r['split']==split]


def check_equivalence(source,out):
    rows=rows_for(source,'test')
    selected=[r for r in rows if r['a'] in ['315966113460081000','315966107460266000']]
    selected += [rows[0]]
    configs=read(out/'configs_initial.json'); policy=load_policy(out,'M0'); records=[]
    for row in selected:
        c=base.load_pair(row); base.prepare_dt(c,source)
        for seed in [42069,42070]:
            outputs={}
            for mode in ['M0','M1','M2']:
                outputs[mode]=run(c,mode,seed,out/'equivalence',policy,configs[mode])
            f=out/'equivalence'/'runs'/f'{row["key"]}_{seed}_M0'/'prediction.npz'
            reference=np.load(f)['residual_flow']
            for mode in ['M1','M2']:
                folder=out/'equivalence'/'runs'/f'{row["key"]}_{seed}_{mode}'
                pred=np.load(folder/'prediction.npz')['residual_flow']
                a=outputs['M0'][0]; b=outputs[mode][0]
                d0=[(d['step'],d['action']) for d in outputs['M0'][1]]
                d1=[(d['step'],d['action']) for d in outputs[mode][1]]
                err=float(np.max(np.abs(pred-reference)))
                record=dict(key=row['key'],seed=seed,mode=mode,max_flow_difference=err,
                    identical_actions=d0==d1,identical_steps=a['steps']==b['steps'],
                    identical_best_step=a['best_step']==b['best_step'],same_init=a['init_sha256']==b['init_sha256'],
                    same_dt=a['dt_sha256']==b['dt_sha256'])
                records.append(record)
                assert err<=1e-6 and all(record[k] for k in ['identical_actions','identical_steps','identical_best_step','same_init','same_dt']),record
            print('EQUIVALENCE',row['key'],seed,flush=True)
        del c;torch.cuda.empty_cache()
    base.dump(out/'equivalence.json',records)


def validate(source,out):
    """Full optimizer executions on validation scene only; freeze before test."""
    candidates=[(p,m) for p in [.03,.1,.2] for m in [20,80]]
    initial=read(out/'configs_initial.json'); records=[]
    # Original MLP on the validation set sets an accuracy guard and measured reference cost.
    for row in rows_for(source,'val'):
        c=base.load_pair(row);base.prepare_dt(c,source)
        for seed in [42069,42070]:
            dest=out/'validation'/'baseline'
            met,_,_=run(c,'M2',seed,dest,load_policy(out,'M2'),initial['M2'],predict=False)
            records.append(dict(candidate='baseline',**met))
            for mode in ['M3','M4']:
                policy=load_policy(out,mode)
                for penalty,minimum in candidates:
                    tag=f'{mode}_p{penalty}_m{minimum}'
                    config=dict(penalty=penalty,minimum=minimum)
                    met,_,_=run(c,mode,seed,out/'validation'/tag,policy,config,predict=False)
                    records.append(dict(candidate=tag,penalty=penalty,minimum=minimum,**met))
        del c;torch.cuda.empty_cache()
        print('VALIDATED',row['key'],flush=True)
    base.csvout(out/'validation.csv',records)
    reference=[r for r in records if r['candidate']=='baseline']
    ref_error=float(np.mean([r['epe_dynamic'] for r in reference]))
    ref_time=float(np.mean([r['total_seconds'] for r in reference]))
    ref_index={(r['key'],r['seed']):r for r in reference}
    summaries=[];chosen={**initial}
    for mode in ['M3','M4']:
        options=[]
        for penalty,minimum in candidates:
            tag=f'{mode}_p{penalty}_m{minimum}';rs=[r for r in records if r['candidate']==tag]
            err=float(np.mean([r['epe_dynamic'] for r in rs]));secs=float(np.mean([r['total_seconds'] for r in rs]))
            # Predeclared validation objective: 0.03m penalty for one reference runtime;
            # precision guard: no more than 0.01m higher mean dynamic EPE than M2.
            entry=dict(model=mode,penalty=penalty,minimum=minimum,epe_dynamic=err,seconds=secs,
                utility=err+.03*secs/ref_time,accuracy_guard=err<=ref_error+.01)
            options.append(entry);summaries.append(entry)
        eligible=[x for x in options if x['accuracy_guard']]
        best=min(eligible or options,key=lambda x:x['utility'])
        chosen[mode]=dict(penalty=best['penalty'],minimum=best['minimum'],validation_guard_passed=bool(eligible))
    base.dump(out/'configs_frozen.json',chosen)
    base.dump(out/'validation_selection.json',dict(reference_error=ref_error,reference_seconds=ref_time,
        objective='mean dynamic EPE + 0.03m * runtime / reference runtime',accuracy_tolerance_m=.01,
        test_not_used=True,candidates=summaries,chosen=chosen))


def evaluate(source,out,repeats=2,modes=None):
    modes=modes or MODES
    configs=read(out/'configs_frozen.json'); policies={m:load_policy(out,m) for m in modes}
    rows=rows_for(source,'test')
    # Warm every policy/observer path. No warmup results enter formal summaries.
    c=base.load_pair(rows[0]);base.prepare_dt(c,source)
    for m in modes:
        run(c,m,42069,out/'warmup',policies[m],configs.get(m,{}),cap=180,predict=False)
    del c;torch.cuda.empty_cache()
    records=[]
    for repeat in range(repeats):
        for i,row in enumerate(rows):
            c=base.load_pair(row);base.prepare_dt(c,source)
            for seed in [42069,42070]:
                order=list(modes);random.Random(20261210+repeat*100000+i*100+seed).shuffle(order)
                for mode in order:
                    dest=out/f'repeat_{repeat}'
                    folder=dest/'runs'/f'{row["key"]}_{seed}_{mode}'
                    if (folder/'metrics.json').exists(): met=read(folder/'metrics.json')
                    else:
                        met,_,_=run(c,mode,seed,dest,policies[mode],configs.get(mode,{}),predict=repeat==0)
                    records.append(dict(repeat=repeat,order_index=order.index(mode),**met))
                    print('FORMAL',repeat,i,seed,mode,met['steps'],round(met['total_seconds'],3),flush=True)
            del c;torch.cuda.empty_cache()
        base.csvout(out/'formal.csv',records)
    base.dump(out/'formal_complete.json',dict(rows=len(records),repeats=repeats,pairs=len(rows),seeds=[42069,42070],
        modes=modes,profile=False,includes=['DT rebuild','optimizer','groups','features','probe','policy'],
        excludes=['input file loading','GT scoring','prediction disk writes']))


def diagnostics(source,out):
    configs=read(out/'configs_frozen.json')
    selected=rows_for(source,'test')
    keys=['315966113460081000','315966107460266000']
    rows=[r for r in selected if r['a'] in keys]+[selected[0],selected[-1]]
    for row in rows:
        c=base.load_pair(row);base.prepare_dt(c,source)
        # Known vehicle-81 case is shown for both predeclared optimizer seeds,
        # including the previously observed difficult second initialization.
        seeds=[42069,42070] if row['a']=='315966113460081000' else [42069]
        for seed in seeds:
            for mode in ['M0','M2','M3','M4']:
                run(c,mode,seed,out/'diagnostics',load_policy(out,mode),configs[mode],profile=True,predict=False)
        del c;torch.cuda.empty_cache()
    # CPU-only inference timing: feature input is already present, including preprocessing.
    X=np.asarray([s['features'] for s in read(source/'training_samples.json')][:100])
    timings=[]
    for mode in ['M0','M3','M4']:
        model=load_policy(out,mode)
        for x in X: model.predict(x[None])
        lat=[]
        for _ in range(10):
            for x in X:
                t=time.perf_counter();model.predict(x[None]);lat.append(time.perf_counter()-t)
        timings.append(dict(mode=mode,mean_us=float(np.mean(lat)*1e6),p50_us=float(np.quantile(lat,.5)*1e6),
            p95_us=float(np.quantile(lat,.95)*1e6),count=len(lat),includes='StandardScaler and sklearn predict'))
    base.csvout(out/'inference_microbenchmark.csv',timings)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--stage',choices=['train','equivalence','validate','evaluate','diagnostics','all'],default='all')
    ap.add_argument('--repeats',type=int,default=2)
    ap.add_argument('--modes',choices=MODES,nargs='+',default=MODES,
                    help='Default is the full comparison. Select M1/M2 for a standalone optimized evaluation.')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    for stage,fn in [('train',train),('equivalence',check_equivalence),('validate',validate),
                     ('evaluate',evaluate),('diagnostics',diagnostics)]:
        if a.stage in [stage,'all']:
            print('STAGE',stage,flush=True)
            if stage=='evaluate':fn(a.source,a.out,a.repeats,a.modes)
            else:fn(a.source,a.out)
    print('MLP_OPT_COMPLETE',flush=True)


if __name__=='__main__':main()

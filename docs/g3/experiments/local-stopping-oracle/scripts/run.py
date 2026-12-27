import inspect,json,csv,hashlib,pickle,sys,time,shutil,os
from pathlib import Path
from oracle import solve,np
import h5py,torch
np.NaN=np.nan
D=Path('../g3-d1-v1')
O=Path('../fastnsf_adaptive/results')
G=D/'repo/experiments/fastnsf-graph-controls-20261213/code'
sys.path.insert(0,str(G))
import accelerated as ac
from run_controls import base,read,dump,sha
from src.utils.eval_metric import evaluate_leaderboard,evaluate_leaderboard_v2,OfficialMetrics
from src.utils.av2_eval import CATEGORY_TO_INDEX
classes={v:k for k,v in CATEGORY_TO_INDEX.items()}
torch.set_num_threads(1)
weight=O/'E_mlp.pkl'
assert sha(weight)==read(D/'repo/experiments/g3-heldout-av2-20261216/freeze.json')['weight']
model=pickle.loads(weight.read_bytes())
assert model[-1].hidden_layer_sizes==(32,16) and model.n_features_in_==19
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def load_dt(c,r):
    DT,_,_=base.classes()
    p,q=c['p'],c['q']
    lo=torch.floor(torch.minimum(p.min(0).values,q.min(0).values)*10-1)/10
    hi=torch.ceil(torch.maximum(p.max(0).values,q.max(0).values)*10+1)/10
    cache={'main':O,'heldout':D,'development':Path.cwd()}[r['split']]
    file=cache/'dt_cache'/(r['key']+'.pt')
    if not file.exists():
        assert cache==Path.cwd()
        file.parent.mkdir(exist_ok=True)
        base.seedall(12345)
        dt=DT(q,lo,hi,10,base.DEVICE)
        torch.save(dt.D.cpu(),file.with_suffix('.partial'))
        file.with_suffix('.partial').rename(file)
        del dt
    # Only D and grid origin/spacing enter the original interpolation method.
    dt=DT.__new__(DT)
    dt.D=torch.load(file,map_location=base.DEVICE,weights_only=True)
    dt.Vx,dt.Vy,dt.Vz=[v.reshape(1) for v in lo]
    dt.device=base.DEVICE;dt.grid_factor=10
    c['dt_ref']=dt.D
    return dt,file

def trace(c,dt,r,seed,check):
    src=inspect.getsource(ac.accelerated)
    hist={};now={};export={};stop=[]
    prefix=[]
    m=c['score']
    def capture(step,flow,best,k,reason):
        if not stop and (reason=='M1_stop' or step==500):stop.append(step)
        if step%(10 if int(r['dense']) else 20)==0 or step in stop:
            now[step]=flow.detach().cpu().numpy()[m].copy()
            hist[step]=best.detach().cpu().numpy()[m].copy()
            export[step]=int(k)
            if not stop or step==stop[0]:prefix.append((step,digest(flow.detach().cpu().numpy()),digest(best.detach().cpu().numpy())))
    def build(source,cb):
        marker="            if reason=='M1_stop' or step==500: break"
        assert marker in source and 'dt = DT(q, mn, mx, 10, base.DEVICE)' in source
        source=source.replace('dt = DT(q, mn, mx, 10, base.DEVICE)','dt = shared').replace(marker,
            "            cb(step,flow,best_flow,best_idx if history_gpu is not None else best_step,reason)\n"+marker)
        env=dict(vars(ac),cb=cb,shared=dt)
        exec(source,env)
        return env['accelerated']
    full=src.replace("if reason=='M1_stop' or step==500: break","if reason=='M1_stop' or step==500: break")
    marker="            if reason=='M1_stop' or step==500: break"
    env=dict(vars(ac),cb=capture,shared=dt)
    full=full.replace('dt = DT(q, mn, mx, 10, base.DEVICE)','dt = shared').replace(marker,
        """            cb(step,flow,best_flow,best_idx if history_gpu is not None else best_step,reason)
            if step==500: break
            if reason=='M1_stop':
                ctl.deadline=501
                reason='post_stop'""")
    exec(full,env)
    p,met,dec,_=env['accelerated'](c,'G3',seed,model)
    assert met['steps']==500 and met['graph_replays']==497 and len(stop)==1 and np.array_equal(p[m],hist[500])
    t=stop[0]
    dec=[x for x in dec if x['step']<=t]
    extra=0.
    if check:
        st=time.monotonic()
        other=[]
        def verify(i,f,b,k,reason):
            if i in hist:other.append((i,digest(f.detach().cpu().numpy()),digest(b.detach().cpu().numpy())))
        pred,ref,ds,_=build(src,verify)(c,'G3',seed,model)
        assert prefix==other and ref['steps']==t and ref['best_step']==export[t] and np.array_equal(pred[m],hist[t]) and dec==ds
        extra=time.monotonic()-st
    return hist,now,export,t,met,dec,extra

def metadata(r,c):
    idx=c['indices'][c['score']]
    path=Path(r['path']) if r['split']!='main' else Path('data')/(r['scene']+'.h5')
    with h5py.File(path) as h:
        g=h[r['a']]
        x=g['lidar'][:,:3].astype('f4')
        eg=g['ego_motion'][:]
        rigid=(x[c['indices']]@eg[:3,:3].T+eg[:3,3]-x[c['indices']])[c['score']]
        gt=g['flow'][:][idx]
        cat=g['flow_category_indices'][:].ravel()[idx]
        ids=c['ids'][c['score']].astype(int)
        mapped=g['flow_instance_id'][:].ravel()[idx]
        assert np.array_equal(ids>0,mapped>0)
        assert len(np.unique(np.stack([ids,mapped],1),axis=0))==len(np.unique(ids))==len(np.unique(mapped))
        return idx,x[idx],gt,rigid,cat,ids

def official(p,pc,gt,rigid,cat):
    args=tuple(map(torch.from_numpy,(p+rigid,rigid,pc,gt,np.ones(len(gt),bool),cat)))
    e=evaluate_leaderboard(*args)
    buckets=evaluate_leaderboard_v2(*args)
    fg=cat>0
    d=(torch.from_numpy(gt-rigid).norm(dim=1)>=.05).numpy()
    out={}
    for k,m in zip(('FD','FS','BS'),(fg&d,fg&~d,~fg&~d)):
        out['n'+k]=int(m.sum())
        out[k]=float(e['EPE_'+k]) if m.any() else None
    out['three']=float(np.mean([out[k] for k in ('FD','FS','BS')])) if min(out['n'+k] for k in ('FD','FS','BS')) else None
    obj=OfficialMetrics();obj.step(e,buckets);obj.normalize()
    val=obj.bucketed['Mean']['Dynamic']
    out['bnepe']=float(val) if np.isfinite(val) else None
    return out,[dict(name=b.name,thresholds_range=list(map(str,b.thresholds_range)),avg_epe=float(b.avg_epe),avg_range=float(b.avg_range),count=int(b.count)) for b in buckets]

def process(r,c,dt,seed,folder,dtsha,check):
    start=time.monotonic()
    hist,now,exp,t,met,dec,extra=trace(c,dt,r,seed,check)
    scoring=time.monotonic()
    idx,x,gt,rigid,cat,ids=metadata(r,c)
    truth=c['gt'][c['score']]
    dyn=c['dynamic'][c['score']]
    motion=np.linalg.norm(truth,axis=1)
    dist=dt.torch_bilinear_distance(c['p']).cpu().numpy()[c['score']]
    record=dict(**r,seed=seed,dtsha=dtsha,stop=t,export=exp[t],trace_s=met['total_seconds'],verify_s=extra,checked=check,
        motion=float(motion.mean()),max_motion=float(motion.max()),dt_mean=float(dist.mean()),dt_q=np.quantile(dist,[.1,.5,.9]).tolist(),decisions=dec)
    details={}
    for kind,h in [('best',20),('instant',20)]+([('best',10),('best',50)] if int(r['dense']) else []):
        which=hist if kind=='best' else now
        cand={i:v for i,v in which.items() if i%h==0}
        if kind=='best':cand[t]=hist[t]
        else:cand[exp[t]]=hist[t]
        anchor=t if kind=='best' else exp[t]
        main=kind=='best' and h==20
        scores,info,preds,objs,curves,te=solve(cand,anchor,truth,dyn,ids,main)
        details[kind+str(h)]=dict(scores=scores,info=info)
        if main:
            buckets={}
            for k,p in preds.items():
                stats,buckets[k]=official(p,x,gt,rigid,cat)
                scores[k].update(stats)
            np.savez_compressed(folder/'pred.npz',idx=idx,tE=te,**preds)
            with np.load(folder/'pred.npz') as z:
                for k,p in preds.items():assert np.array_equal(z[k],p)
            for o in objs:
                mask=dyn&(ids==o['instance'] if o['instance'] else ids<=0)
                o.update(category=classes[int(np.bincount(cat[mask]).argmax())] if o['instance'] else 'unassigned',
                         speed=o['motion']*1e9/(int(r['b'])-int(r['a'])),xy=x[mask,:2].mean(0).tolist(),gt=truth[mask,:2].mean(0).tolist(),
                         flow=[p[mask,:2].mean(0).tolist() for _,p in sorted(cand.items())])
            record.update(objects_data=objs,buckets=buckets,curves={k:v.tolist() for k,v in curves.items()},times=sorted(cand))
    record.update(details=details,export_map=exp,pred_hash=sha(folder/'pred.npz'),score_s=time.monotonic()-scoring,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    return record

def execute(rows):
    free=lambda:shutil.disk_usage('.').free
    for i,r in enumerate(rows):
        dest=Path('runs')/r['key']
        def valid(folder):
            if not (folder/'result.json').exists():return False
            assert sha(folder/'pred.npz')==read(folder/'result.json')['pred_hash']
            return True
        if all(valid(dest/str(s)) for s in (42069,42070)):continue
        before=free()
        assert before>950*2**20
        torch.cuda.reset_peak_memory_stats()
        c=base.load_pair(r)
        dt,file=load_dt(c,r)
        dtsha=sha(file)
        for seed in (42069,42070):
            folder=dest/str(seed)
            if valid(folder):continue
            folder.mkdir(parents=True,exist_ok=True)
            rec=process(r,c,dt,seed,folder,dtsha,i<3)
            rec.update(disk_delta=before-free(),dt_bytes=file.stat().st_size)
            dump(folder/'result.json',rec)
            assert valid(folder)
            print(i,r['key'],seed,rec['stop'],rec['export'],rec['trace_s'],rec['score_s'],rec['peak_mib'],free(),flush=True)
        assert all(read(dest/str(s)/'result.json')['dtsha']==dtsha for s in (42069,42070))
        del c,dt
        if r['split']=='development':
            assert file.resolve().parent==Path.cwd()/'dt_cache' and not file.is_symlink()
            file.unlink()
        if i==2:
            sizes=[sum(p.stat().st_size for p in (Path('runs')/x['key']).rglob('*') if p.is_file()) for x in rows[:3]]
            print('PILOT_OK',sizes,free())
            assert max(sizes)*243+950*2**20<free()
    print('RUN_OK')

if __name__=='__main__':
    manifests=Path('manifests')
    for name,h in read(manifests/'split_audit.json')['hashes'].items():assert sha(manifests/name)==h
    sets=[list(csv.DictReader(p.open())) for p in sorted(manifests.glob('*manifest.csv')) if 'future' not in p.name]
    assert sorted(map(len,sets))==[15,31,200]
    execute([s[0] for s in sets]+[r for s in sets for r in s[1:]])

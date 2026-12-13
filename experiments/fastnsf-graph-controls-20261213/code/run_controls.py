"""GPU-only paired benchmark. Run from a fresh staging directory."""
from controls import control, torch, np, base
from run_gpu import execute, read, dump, sha, csvout, audit_predictions, run, package
from pathlib import Path
import argparse, random, time, pickle, importlib.metadata, sys

HERE=Path(__file__).resolve().parent
NAMES=['A','A_CG','B500','B500_CG','G3']
SEEDS=[42069,42070]
ROOT=Path('/root/autodl-tmp/fastnsf_adaptive')


def one(c,name,seed,model):
    if not name.endswith('_CG'):
        return execute(c,name,seed,model if name=='G3' else None)
    base.sync()
    tic=time.perf_counter()
    p,m=control(c,name,seed)
    base.sync()
    m['outer_seconds']=time.perf_counter()-tic
    scores,obj=base.score(p,c)
    m.update(scores)
    return p,m,[],obj


def compare(ref,new):
    a,x=ref[:2]; b,y=new[:2]
    return dict(same_flow=bool(np.array_equal(a,b)),max_diff=float(np.abs(a-b).max()),
                same_steps=x['steps']==y['steps'],same_best=x['best_step']==y['best_step'],
                same_loss=x['best_loss']==y['best_loss'],same_updates=x['updates']==y['updates'])


def equivalent(check):
    return all(v for k,v in check.items() if k.startswith('same_'))


def load(row,source):
    c=base.load_pair(row)
    if not (source/'dt_cache'/(row['key']+'.pt')).is_file():
        raise RuntimeError('Missing frozen distance field '+row['key'])
    base.prepare_dt(c,source)
    run(c,'B',42069,None,reference_cap=3)
    return c


def smoke(row,source,out,model):
    c=load(row,source)
    checks=[]
    for seed in SEEDS:
        for old,new in [('A','A_CG'),('B500','B500_CG'),('M1','G3')]:
            ref=one(c,old,seed,model) if old!='M1' else execute(c,'M1',seed,model)
            res=one(c,new,seed,model)
            check=compare(ref,res)
            checks.append(dict(model=new,seed=seed,**check))
            dump(out/'validation.json',checks)
            if not equivalent(check):raise RuntimeError(checks[-1])
            assert res[1]['graph_replays']==res[1]['steps']-3
            assert new!='B500_CG' or res[1]['steps']==500


def summarize(out):
    rows=[read(p) for p in sorted((out/'runs').glob('*/metrics.json'))]
    keys=sorted({(r['key'],r['seed']) for r in rows})
    idx={(r['model'],(r['key'],r['seed']),r['repeat']):r for r in rows}
    assert len(rows)==len(idx)==620 and len(keys)==62
    csvout(out/'per_run.csv',rows)
    def flow(r):
        with np.load(out/'runs'/r['run_id']/'prediction.npz') as z:
            return z['residual_flow'],r
    checks=[]
    for k in keys:
        for old,new in [('A','A_CG'),('B500','B500_CG')]:
            for j in [0,1]:
                a,b=idx[old,k,j],idx[new,k,j]
                check=compare(flow(a),flow(b))
                checks.append(dict(run_id=b['run_id'],**check))
                assert b['graph_replays']==b['steps']-3
                assert new!='B500_CG' or b['steps']==500
    csvout(out/'equivalence.csv',checks)
    assert len(checks)==248 and all(equivalent(x) for x in checks)
    def val(n,k,f):
        return (idx[n,k,0][f]+idx[n,k,1][f])/2
    def success(n,k):
        a=val('A',k,'epe_dynamic'); b=val(n,k,'epe_dynamic')
        return a>.2 and b<=.2 and a-b>=.1
    recoverable=[k for k in keys if success('B500',k)]
    table=[]
    for n in NAMES:
        subset=[r for r in rows if r['model']==n]
        def avg(f):return float(np.mean([m[f] for m in subset]))
        hits=sum(success(n,k) for k in recoverable)
        table.append({'组别':n,'实测次数':len(subset),'平均秒':avg('total_seconds'),
            'P50秒':float(np.percentile([m['total_seconds'] for m in subset],50)),
            'P95秒':float(np.percentile([m['total_seconds'] for m in subset],95)),
            '建图毫秒':1000*avg('capture_seconds'),'含清理秒':avg('outer_seconds'),
            '动态EPE米':avg('epe_dynamic'),'全部EPE米':avg('epe_all'),'静态EPE米':avg('epe_static'),
            '平均轮数':avg('steps'),'救回数':hits,'可恢复数':len(recoverable),
            '救回率':hits/len(recoverable) if recoverable else None})
    csvout(out/'comparison.csv',table)
    rng=np.random.default_rng(42069)
    pairs=[]
    for a,b in [('A','A_CG'),('B500','B500_CG'),('A_CG','G3'),('B500_CG','G3')]:
        x,y=[np.array([val(n,k,'total_seconds') for k in keys]) for n in (a,b)]
        assert all(keys[i][0]==keys[i+1][0] for i in range(0,62,2))
        d=(y-x).reshape(31,2).mean(1)
        low,high=np.quantile(d[rng.integers(0,31,(5000,31))].mean(1),[.025,.975])
        pairs.append(dict(before=a,after=b,time_delta_s=d.mean(),lo95=low,hi95=high,
            saved_pct=100*(1-y.mean()/x.mean()),faster_pairs=int(np.sum(y<x)),
            dynamic_epe_delta=np.mean([val(b,k,'epe_dynamic')-val(a,k,'epe_dynamic') for k in keys])))
    csvout(out/'paired.csv',pairs)
    print(table,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=ROOT/'results')
    ap.add_argument('--data',type=Path,default=ROOT/'data')
    ap.add_argument('--out',type=Path,default=HERE.parent/'results')
    args=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    out=args.out.resolve()
    assert not out.is_relative_to(HERE)
    out.mkdir(parents=True,exist_ok=True)
    model_file=args.source/'E_mlp.pkl'
    assert sha(model_file)=='92364f21d68e47b24f6982cd81f74c4d734cc84bc95ca1484be0ffff0ab4142c'
    with model_file.open('rb') as f:model=pickle.load(f)
    rows=read(HERE/'split_original.json')
    for row in rows:row['path']=str((args.data/(row['scene']+'.h5')).resolve())
    test=[x for x in rows if x['split']=='test']
    assert len(test)==31
    env=dict(gpu=torch.cuda.get_device_name(),python=sys.version,cuda=torch.version.cuda,
        versions={n:importlib.metadata.version(n) for n in ['torch','numpy','h5py','FastGeodis','scikit-learn']},
        source={p.relative_to(HERE).as_posix():sha(p) for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts},
        model=sha(model_file),data=str(args.data),source_path=str(args.source),seeds=SEEDS,repeats=2,methods=NAMES)
    if (out/'environment.json').exists():assert read(out/'environment.json')==env
    dump(out/'environment.json',env)
    dump(out/'split_resolved.json',rows)
    t=time.time()
    def status(phase,count):dump(out/'progress.json',dict(state=phase,completed=count,total=620,started_at=t,updated_at=time.time()))
    done=len(list((out/'runs').glob('*/metrics.json')))
    status('validation',done)
    smoke(next(r for r in rows if r['split']=='val'),args.source,out,model)
    for row in test:
        c=load(row,args.source)
        tasks=[(s,j,n) for s in SEEDS for j in [0,1] for n in NAMES]
        random.Random(int(row['a'])%100000).shuffle(tasks)
        for s,j,n in tasks:
            ident=f"{row['key']}_{s}_{n}_r{j}"
            folder=out/'runs'/ident
            if (folder/'metrics.json').exists():continue
            p,m,ds,objs=one(c,n,s,model)
            m.update(run_id=ident,repeat=j)
            folder.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(folder/'prediction.npz',residual_flow=p,source_indices=c['indices'],best_step=m['best_step'])
            dump(folder/'decisions.json',ds)
            csvout(folder/'objects.csv',objs)
            dump(folder/'metrics.json',m)
            done+=1
            status('formal',done)
            print(done,ident,m['total_seconds'],m['epe_dynamic'],flush=True)
        del c
    status('audit',done)
    audit_predictions(out,test)
    assert read(out/'prediction_audit.json')['identical_repeated_flows']
    summarize(out)
    status('verified',done)
    package(out)
    status('complete',done)


if __name__=='__main__':main()

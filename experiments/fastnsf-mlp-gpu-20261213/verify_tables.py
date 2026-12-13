"""Check the downloaded run bundle and export UTF-8 CSV with per-seed counts."""
import json, csv, hashlib, zipfile, math, sys
from statistics import mean
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-10), (x,y)


def verify(folder):
    root=Path(folder).resolve()
    meta=read(root/'table_results_checksum.json')
    bundle=root/'table_results.zip'
    assert bundle.stat().st_size==meta['bytes'] and sha(bundle)==meta['sha256']
    with zipfile.ZipFile(bundle) as pack:
        assert all((root/n).resolve().is_relative_to(root) for n in pack.namelist())
        assert len(set(pack.namelist()))==len(pack.namelist())
        pack.extractall(root)
    r=root/'results'
    assert read(r/'progress.json')['state']=='complete'
    for name,h in read(r/'source_fingerprint.json').items():
        assert sha(root/'code'/name)==h
    for model in read(r/'training.json'):
        assert sha(r/'models'/(model['model']+'.pkl'))==model['model_sha256']=='92364f21d68e47b24f6982cd81f74c4d734cc84bc95ca1484be0ffff0ab4142c'
    valid=read(r/'equivalence_audit.json')
    assert len(valid)==6 and all(x['same_flow'] and x['same_decisions'] and x['same_metrics'] for x in valid)
    cpu=read(r/'prediction_audit.json')
    assert cpu['predictions']==620 and cpu['all_GT_metrics_recomputed'] and cpu['all_finite'] and cpu['identical_repeated_flows']
    flow=read(r/'execution_audit.json')
    assert flow['comparisons']==flow['same_flow']==flow['same_decisions']==flow['same_metrics']==496
    assert flow['max_abs_difference']==0
    assert read(root/'cross_audit.json')['pointwise_identical']==dict(A=62,B500=62,M1=62)
    rows=[read(p) for p in sorted((r/'runs').glob('*/metrics.json'))]
    assert len(rows)==620 and {x['run_id'] for x in rows}==set(read(r/'prediction_manifest.json'))
    models=['A','B500','M1','G1','G2','G3']
    labels=['原始FastNSF','固定500轮','原M1','G1 减少同步','G2 在GPU保留最佳结果','G3 CUDA图']
    def ident(m):
        return m['key'],m['seed']
    idx={(x['model'],ident(x),x['repeat']):x for x in rows}
    keys=sorted({ident(x) for x in rows})
    assert len(keys)==62 and len(idx)==620
    assert len(set(k for k,s in keys))==31
    def metric(n,k,rep=0):
        return idx[n,k,rep]
    def epe(n,k):
        return metric(n,k)['epe_dynamic']
    def success(n,k):
        return epe(n,k)<=.2 and epe('A',k)-epe(n,k)>=.1
    def timing(n,k):
        return mean(metric(n,k,i)['total_seconds'] for i in ([0] if n in models[:2] else [0,1]))
    rec={k for k in keys if epe('A',k)>.2 and success('B500',k)}
    saved={k for k in rec if success('M1',k)}
    details=[]
    for k in keys:
        base=metric('M1',k)
        ref=None
        for n in models[2:]:
            for j in [0,1]:
                m=metric(n,k,j)
                assert m['base_stop']==metric('A',k)['steps']
                assert m['updates']==m['steps']-1 and m['backward_calls']==m['updates']+int(n=='G3')
                assert m['graph_replays']==(m['steps']-3 if n=='G3' else 0)
                assert all(m[f]==base[f] for f in ('epe_all','epe_dynamic','epe_static','best_step','steps','updates','best_loss','continued'))
                assert m['total_seconds']<=m['outer_seconds']
                ds=read(r/'runs'/m['run_id']/'decisions.json')
                clean=[{f:v for f,v in d.items() if f!='seconds'} for d in ds]
                if ref is None:ref=clean
                assert clean==ref
                for d in ds:
                    if d['action']=='committed_continue':continue
                    assert (d['action']=='continue')==(d['predicted_gain'][-1]>.05 and d['step']<500)
                    if d['action']=='continue':assert d['deadline']==min(d['step']+160,500)
        details.append({'帧对':k[0],'随机种子':k[1],'是否追加':base['continued'],'原始停止轮':base['base_stop'],
                        '实际轮数':base['steps'],'最佳轮':base['best_step'],'可恢复':k in rec,'救回':k in saved,
                        '原始动态EPE_米':epe('A',k),'四种M1动态EPE_米':epe('M1',k),
                        **{n+'_秒':timing(n,k) for n in models},
                        'G3较原M1耗时减少_pct':100*(1-timing('G3',k)/timing('M1',k))})
    save(root/'逐帧GPU对照.csv',details)
    tab={x['model']:x for x in load(r/'comparison.csv')}
    ci={x['model']:x for x in load(r/'paired_timing.csv')}
    t0=float(tab['M1']['mean_seconds'])
    main=[]
    for n,label in zip(models,labels):
        x=tab[n]
        subset=[m for m in rows if m['model']==n]
        assert len(subset)==(62 if n in models[:2] else 124)
        for a,b in [('total_seconds','mean_seconds'),('steps','mean_iterations'),('outer_seconds','outer_seconds'),('epe_dynamic','epe_dynamic'),('epe_all','epe_all'),('epe_static','epe_static')]:
            check(mean(m[a] for m in subset),x[b])
        hits={k for k in rec if success(n,k)}
        check(len(hits)/len(rec),x['rescue_rate'])
        ms=float(x['mean_seconds'])
        check(ms-t0,ci[n]['paired_mean_seconds_delta'])
        main.append({'版本':label,'实测次数':len(subset),'平均耗时_秒':round(ms,6),
            'P50_秒':round(float(x['p50_seconds']),6),'P95_秒':round(float(x['p95_seconds']),6),
            '相对原M1节省时间_pct':round(100*(1-ms/t0),3),'相对原M1加速倍数':round(t0/ms,4),
            '动态EPE_米':round(float(x['epe_dynamic']),7),'全部EPE_米':round(float(x['epe_all']),7),
            '静态EPE_米':round(float(x['epe_static']),7),'平均迭代轮数':round(float(x['mean_iterations']),3),
            '救回组合数':len(hits),'可恢复组合数':len(rec),'救回率_pct':round(100*len(hits)/len(rec),3),
            '平均含清理耗时_秒':round(float(x['outer_seconds']),6),'平均建图耗时_毫秒':round(float(x['capture_seconds'])*1000,3),
            '较原M1耗时差95pct区间下界_秒':round(float(ci[n]['lower_95']),6),
            '较原M1耗时差95pct区间上界_秒':round(float(ci[n]['upper_95']),6)})
    save(root/'GPU加速对照表.csv',main)
    paired=[]
    for f,group in [('全部',keys),('未追加',[k for k in keys if not metric('M1',k)['continued']]),
                    ('有追加',[k for k in keys if metric('M1',k)['continued']])]:
        for a,b in [('M1','G1'),('G1','G2'),('G2','G3'),('M1','G3')]:
            start,end=[mean(timing(n,k) for k in group) for n in [a,b]]
            paired.append({'分组':f,'帧对与种子组合数':len(group),'改动前':a,'改动后':b,
                           '改动前_秒':round(start,6),'改动后_秒':round(end,6),
                           '平均节省_秒':round(start-end,6),'节省时间_pct':round(100*(1-end/start),3),
                           '改动后更快的组合数':sum(timing(a,k)>timing(b,k) for k in group)})
    save(root/'逐步加速与分组.csv',paired)
    verified=dict(status='passed',sha256=meta['sha256'],frame_seed_pairs=len(keys),recoverable=len(rec),
                  rescued=len(saved),comparisons_vs_M1_excl_self=flow['same_flow']-62,
                  optimized_vs_M1=372,execution_audit=flow,prediction_audit=cpu)
    (root/'local_verification.json').write_text(json.dumps(verified,indent=2),encoding='utf-8')
    print(verified)


if __name__=='__main__':
    verify(sys.argv[1])

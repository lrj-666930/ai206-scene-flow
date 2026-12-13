"""Offline audit and table export. Uses only recorded GPU runtimes and predictions."""
from pathlib import Path
from statistics import mean
import csv,hashlib,json,math,zipfile,sys
root=Path(sys.argv[1]).resolve()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def csvread(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def csvout(p,ls):
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(ls[0]));w.writeheader();w.writerows(ls)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-9),(a,b)
archive=root/'table_results.zip'
meta=read(root/'table_results_checksum.json')
assert sha(archive)==meta['sha256'] and archive.stat().st_size==meta['bytes']
with zipfile.ZipFile(archive) as z:
    assert len(z.namelist())==len(set(z.namelist()))
    assert all((root/n).resolve().is_relative_to(root) for n in z.namelist())
    z.extractall(root)
r=root/'results'
proc=read(r/'protocol.json')
assert read(r/'progress.json')['state']=='complete'
assert len(read(r/'equivalence_audit.json'))==2 and all(v['pointwise_equal'] and v['passed'] for v in read(r/'equivalence_audit.json'))
audit=read(r/'prediction_audit.json')
assert audit['status']=='passed' and audit['all_GT_metrics_recomputed'] and audit['predictions']==620
manifest=read(r/'prediction_manifest.json')
assert len(manifest)==620
assert all(sha(root/'code'/p)==h for p,h in read(r/'source_fingerprint.json').items())
assert len(read(r/'training.json'))==8
for m in read(r/'training.json'):
    assert sha(r/'models'/(m['model']+'.pkl'))==m['model_sha256']=='92364f21d68e47b24f6982cd81f74c4d734cc84bc95ca1484be0ffff0ab4142c'
    assert m['hidden']==[32,16] and m['reused_baseline'] and m['training_seconds']==0
runs=csvread(r/'per_run.csv')
mets=[read(r/'runs'/a['run_id']/'metrics.json') for a in runs]
assert len(runs)==len(mets)==620 and set(manifest)=={m['run_id'] for m in mets}
lookup={(m['model'],m['key'],m['seed']):m for m in mets}
keys=sorted({(m['key'],m['seed']) for m in mets})
assert len(keys)==62 and len(lookup)==620 and len({k for k,s in keys})==31
def by(name,k):return lookup[(name,*k)]
def err(m):return m['epe_dynamic']
def good(m):return err(m)<=.2
def rescue(k,m):return good(m) and err(by('A',k))-err(m)>=.1
normal={k for k in keys if good(by('A',k))}
rec={k for k in keys if k not in normal and rescue(k,by('B500',k))}
sched=proc['schedules']
decisions={}
for n in sched:
    conf=sched[n];t=conf['threshold_m']
    for k in keys:
        m=by(n,k)
        ds=read(r/'runs'/m['run_id']/'decisions.json')
        ds=[d for d in ds if 'predicted_gain' in d]
        decisions[n,k]=ds
        assert ds and m['base_stop']==by('A',k)['steps'] and len(ds)==m['controller_calls']==m['checks']-m['skipped_checks']
        step=m['base_stop']
        for i,d in enumerate(ds):
            assert d['step']==step and d['threshold_m']==t
            if d['predicted_gain'][-1]>t and step<500:
                assert d['action']=='continue' and d['requested_steps']==(160 if i==0 else conf['later_steps'])
                step=min(500,step+d['requested_steps'])
                assert d['deadline']==step and d['effective_steps']==step-d['step']
            else:assert d['action']=='stop' and i==len(ds)-1
        assert m['steps']==step and (step==500 or ds[-1]['action']=='stop')
        assert m['continued']==(m['steps']>m['base_stop'])
for k in keys:
    for field in ('step','features','predicted_gain'):
        assert all(decisions[n,k][0][field]==decisions['M1_160_t05',k][0][field] for n in sched)
    for prefix in ['M1_160','M1_160_80']:
        ns=[n for n in sched if n.startswith(prefix+'_t')]
        for low,high in zip(ns,ns[1:]):
            assert by(high,k)['steps']<=by(low,k)['steps']
            for d0,d1 in zip(decisions[low,k],decisions[high,k]):
                assert d0['step']==d1['step'] and d0['predicted_gain']==d1['predicted_gain']
tab=[];impact=[];per_pair=[]
tim={v['model']:v for v in csvread(r/'paired_timing.csv')}
refs={'A':'FastNSF 原始早停','B500':'固定500轮'}
for row in csvread(r/'comparison.csv'):
    name=row['model'];ms=[by(name,k) for k in keys]
    for a,b in [('epe_dynamic','epe_dynamic'),('mean_seconds','total_seconds'),('mean_iterations','steps'),('epe_all','epe_all'),('epe_static','epe_static')]:
        check(row[a],mean(v[b] for v in ms))
    saved={k for k in rec if rescue(k,by(name,k))}
    added={k for k in keys if by(name,k)['steps']>by('A',k)['steps']}
    assert len(saved)==int(row['rescued_evaluations']) and len(rec)==int(row['recoverable_evaluations'])
    check(row['normal_extra_iterations_fraction'],len(normal&added)/len(normal))
    if name in sched:check(row['trigger_rate'],len(added)/len(keys))
    label=refs.get(name,'首次160后续80' if '_80_' in name else '每次160')
    t=sched.get(name,{}).get('threshold_m','')
    item={'策略':label,'门槛_米':t,'帧对与种子组合数':len(keys),'动态EPE_米':round(float(row['epe_dynamic']),6),
        '平均耗时_秒':round(float(row['mean_seconds']),6),'P50_秒':round(float(row['p50_seconds']),6),
        'P95_秒':round(float(row['p95_seconds']),6),'平均迭代轮数':round(float(row['mean_iterations']),3),
        '救回数':len(saved),'可恢复失败数':len(rec),'救回率_pct':round(len(saved)/len(rec)*100,3),
        '原本成功数':len(normal),'原本成功仍追加数':len(normal&added),'原本成功仍追加比例_pct':round(len(normal&added)/len(normal)*100,3),
        '首次触发数':len(added) if name in sched else '', '首次触发率_pct':round(100*len(added)/len(keys),3) if name in sched else '',
        '全部点EPE_米':round(float(row['epe_all']),6),'静态点EPE_米':round(float(row['epe_static']),6),
        '平均模型判断次数':round(float(row['controller_calls_mean']),4),'平均控制耗时_秒':round(float(row['controller_seconds_mean']),6)}
    tab.append(item)
    if name not in sched:continue
    ref=name.rsplit('_t',1)[0]+'_t05'
    original={k for k in rec if rescue(k,by(ref,k))}
    earlier={k for k in keys if by(name,k)['steps']<by(ref,k)['steps']}
    blocked={k for k in earlier if k not in added}
    a=mean(by(ref,k)['total_seconds'] for k in keys)
    b=mean(err(by(ref,k)) for k in keys)
    check(tim[name]['paired_mean_seconds_delta'],float(row['mean_seconds'])-a)
    assert tim[name]['reference']==ref
    impact.append({'策略':label,'门槛_米':t,'较本策略0.05节省时间_pct':round(100*(1-float(row['mean_seconds'])/a),3),
        '动态EPE变化_pct':round(100*(float(row['epe_dynamic'])/b-1),3),
        '耗时差_秒':round(float(tim[name]['paired_mean_seconds_delta']),6),
        '耗时差95pct区间下界_秒':round(float(tim[name]['lower_95']),6),'耗时差95pct区间上界_秒':round(float(tim[name]['upper_95']),6),
        '少算组合数':len(earlier),'首次少触发数':len(blocked),'后续更早停数':len(earlier-blocked),
        '少救回数':len(original-saved),'新增救回数':len(saved-original),
        '原本成功少追加数':len(blocked&normal),'动态EPE增加超过2厘米数':sum(err(by(name,k))>err(by(ref,k))+.02 for k in keys)})
    for k in keys:
        m=by(name,k);base=by(ref,k)
        per_pair.append({'策略':label,'门槛_米':t,'帧对':k[0],'随机种子':k[1],'原本成功':k in normal,'可恢复':k in rec,
        '首次预计收益_米':decisions[name,k][0]['predicted_gain'][-1],'首次追加':m['continued'],'总轮数':m['steps'],
        '耗时_秒':m['total_seconds'],'动态EPE_米':err(m),'是否救回':k in saved,'0.05救回':k in original,
        '较0.05节省轮数':base['steps']-m['steps'],'较0.05动态EPE差_米':err(m)-err(base)})
assert len(tab)==10 and len(impact)==8 and len(per_pair)==496
csvout(root/'追加门槛对照表.csv',tab);csvout(root/'门槛变化与救回明细.csv',impact);csvout(root/'逐帧门槛结果.csv',per_pair)
verified=dict(status='passed',runs=620,groups=10,schedule_gate_checks=496,first_state_comparisons=62,normal=len(normal),recoverable=len(rec),prediction_audit=audit,archive_sha256=meta['sha256'])
(root/'local_verification.json').write_text(json.dumps(verified,indent=2),encoding='utf-8')
print(verified)

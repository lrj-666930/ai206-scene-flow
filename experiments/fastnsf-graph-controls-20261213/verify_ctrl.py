from pathlib import Path
import csv,json,math,sys,zipfile,hashlib,statistics
from statistics import mean
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def load(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-9),(a,b)
out=Path(sys.argv[1]).resolve()
progress=read(out/'progress.json')
assert progress['state']=='complete' and progress['completed']==progress['total']==620
assert read(out/'cross_audit.json')['pointwise_identical']==dict(G3=62,A=62,B500=62)
pack=out/'table_results.zip';meta=read(out/'table_results_checksum.json')
assert pack.stat().st_size==meta['bytes'] and sha(pack)==meta['sha256']
with zipfile.ZipFile(pack) as z:
    assert len(z.namelist())==len(set(z.namelist()))
    for name in z.namelist():
        if name.startswith('code/'):
            assert (out/name).read_bytes()==z.read(name)
        else:
            assert (out/name).resolve().is_relative_to(out/'results')
            if name!='results/progress.json':z.extract(name,out)
r=out/'results'
(r/'progress.json').write_bytes((out/'progress.json').read_bytes())
env=read(r/'environment.json')
assert env['gpu']=='NVIDIA GeForce RTX 4090 D'
assert all(sha(out/'code'/p)==h for p,h in env['source'].items())
v=read(r/'validation.json')
eq=load(r/'equivalence.csv')
assert len(v)==6 and len(eq)==248
for row in v+eq:
    assert float(row['max_diff'])==0 and all(str(row[t])=='True' for t in ['same_flow','same_steps','same_best','same_loss','same_updates'])
cpu=read(r/'prediction_audit.json')
assert cpu['status']=='passed' and cpu['predictions']==620 and cpu['identical_repeated_flows'] and cpu['all_finite'] and cpu['all_GT_metrics_recomputed']
rows=[read(p) for p in (r/'runs').glob('*/metrics.json')]
idx={(m['model'],(m['key'],m['seed']),m['repeat']):m for m in rows}
keys=sorted({k for n,k,j in idx})
assert len(idx)==len(rows)==620 and len(keys)==62 and len({k for k,s in keys})==31
assert {m['run_id'] for m in rows}==set(read(r/'prediction_manifest.json'))
assert {m['run_id'] for m in rows if m['model'].endswith('_CG')}=={x['run_id'] for x in eq}
for n,k,j in idx:
    m=idx[n,k,j]
    assert m['updates']==m['steps']-1 and m['total_seconds']<=m['outer_seconds']
    if n in ['G3','B500_CG','A_CG']:assert m['graph_replays']==m['steps']-3 and m['capture_seconds']>0
    for f in ['epe_dynamic','epe_all','epe_static','steps','best_step','best_loss']:
        assert m[f]==idx[n,k,0][f]
        if n.endswith('_CG'):assert m[f]==idx[n[:-3],k,j][f]
    if n.startswith('B500'):assert m['steps']==500
    if n=='G3':assert m['base_stop']==idx['A',k,j]['steps']
def avg(n,k,f='total_seconds'):return mean(idx[n,k,j][f] for j in (0,1))
def e(n,k):return avg(n,k,'epe_dynamic')
def hit(n,k):return e('A',k)>.2 and e(n,k)<=.2 and e('A',k)-e(n,k)>=.1
rec={k for k in keys if hit('B500',k)}
summ=load(r/'comparison.csv')
paired=load(r/'paired.csv')
assert len(summ)==5 and len(paired)==4
new=[]
for row in summ:
    n=row['组别'];sel=[m for m in rows if m['model']==n]
    assert len(sel)==int(row['实测次数'])==124
    for label,f in [('平均秒','total_seconds'),('动态EPE米','epe_dynamic'),('全部EPE米','epe_all'),('静态EPE米','epe_static'),('平均轮数','steps'),('含清理秒','outer_seconds')]:
        close(row[label],mean(m[f] for m in sel))
    close(row['建图毫秒'],1000*mean(m['capture_seconds'] for m in sel))
    times=sorted(m['total_seconds'] for m in sel)
    close(row['P50秒'],statistics.median(times))
    close(row['P95秒'],statistics.quantiles(times,n=100,method='inclusive')[94])
    hits=sum(hit(n,k) for k in rec)
    assert len(rec)==int(row['可恢复数']) and hits==int(row['救回数'])
    close(row['救回率'],hits/len(rec))
    new.append({k:(round(float(val),6) if k not in ['组别','实测次数','救回数','可恢复数','救回率'] else val) for k,val in row.items() if k!='救回率'}|{'救回率_pct':round(100*hits/len(rec),3)})
for row in paired:
    a,b=row['before'],row['after']
    close(row['time_delta_s'],mean(avg(b,k)-avg(a,k) for k in keys))
    close(row['saved_pct'],100*(1-mean(avg(b,k) for k in keys)/mean(avg(a,k) for k in keys)))
    close(row['dynamic_epe_delta'],mean(e(b,k)-e(a,k) for k in keys))
    assert int(row['faster_pairs'])==sum(avg(b,k)<avg(a,k) for k in keys)
    print(a,b,'interval',row['lo95'],row['hi95'],'time ratio',mean(avg(b,k) for k in keys)/mean(avg(a,k) for k in keys),'EPE delta pct',100*(mean(e(b,k) for k in keys)/mean(e(a,k) for k in keys)-1))
save(out/'CUDA图五组对照.csv',new)
save(out/'配对结果.csv',[{'帧对':k[0],'种子':k[1],'可恢复':k in rec,'G3救回':k in rec and hit('G3',k),'G3是否追加':idx['G3',k,0]['continued'],**{n+'平均秒':avg(n,k) for n in env['methods']},**{n+'动态EPE米':e(n,k) for n in env['methods']}} for k in keys])
msg=dict(verified=True,runs=len(rows),smoke=len(v),regressions=len(eq),recovered=sum(hit('G3',k) for k in rec),recoverable=len(rec),archive_sha256=sha(pack),audit=cpu)
print(msg)
(out/'verified.json').write_text(json.dumps(msg,indent=2),encoding='utf8')

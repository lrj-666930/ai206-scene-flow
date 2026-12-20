import csv,json,statistics as st,math,zipfile
from pathlib import Path
p=Path(__file__).resolve().parent
def read(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))
r=read(p/'runs.csv')
names=json.loads((p/'freeze.json').read_text())['names']
assert len(r)==1260
idx={(x['key'],x['seed'],x['name']):x for x in r}
assert len(idx)==1260
pairs={(k,s) for k,s,n in idx}
assert len(pairs)==60
for k,s in pairs:
 for f in ['points','dynamic_points']:assert len({idx[k,s,n][f] for n in names})==1
old=read(p/'prior_runs.csv')
for n,m in [('A','A'),('128x8','ALL2')]:
 print('old equal',n,sum(idx[x['key'],x['seed'],n]['flow_hash']==x['flow_hash'] for x in old if x['name']==m))
cap=[x for x in r if x['steps']=='500' and x['name'] in names[1:11]]
print('cap',len(cap),sum(x['flow_hash']==idx[x['key'],x['seed'],x['name']+'_500']['flow_hash'] for x in cap))
output=[]
for scene in ['all']+sorted({x['scene'] for x in r}):
 for n in names[:11]:
    a=[x for x in r if x['name']==n and scene in ['all',x['scene']]]
    fixed=[idx[x['key'],x['seed'],n+'_500'] for x in a] if n!='A' else []
    def avg(k,b=a,m=1):
        v=[float(x[k])*m for x in b if x[k]]
        return round(st.mean(v),5) if v else ''
    t=sorted(float(x['total_seconds']) for x in a);q=.95*(len(t)-1)
    row=dict(scene=scene[:8],method=n,dynamic_mm=avg('epe_dynamic',a,1000),static_mm=avg('epe_static',a,1000),overall_mm=avg('epe_all',a,1000),time_s=avg('total_seconds'),p95_s=round(t[int(q)]+(t[math.ceil(q)]-t[int(q)])*(q-int(q)),4),steps=avg('steps'),step_ms=avg('loop_ms',fixed),fixed_s=avg('total_seconds',fixed),fixed_dynamic_mm=avg('epe_dynamic',fixed,1000),fixed_overall_mm=avg('epe_all',fixed,1000),controller_ms=avg('controller',a,1000),cap=len([x for x in a if x['steps']=='500']))
    if scene=='all':print(*row.values())
    output.append(row)

assert all(x['flow_hash']==idx[x['key'],x['seed'],x['name']+'_500']['flow_hash'] for x in cap)
assert len(output)==len(read(p/'summary.csv'))
for expected,actual in zip(read(p/'summary.csv'),output):
 for k,v in actual.items():
    if isinstance(v,str):assert v==expected[k]
    else:assert abs(float(expected[k])-v)<1e-6
with zipfile.ZipFile(p/'decisions.zip') as z:
 assert len(z.namelist())==1260
 for fn in z.namelist():
    d=json.loads(z.read(fn))['row']
    assert idx[d['key'],str(d['seed']),d['name']]['flow_hash']==d['flow_hash']
print('Verified summary and 1260 decision records')

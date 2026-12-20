import csv,json,math,statistics as st,zipfile,hashlib
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
root=Path('.')
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def write(n,r):
 with (root/n).open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=r[0]);w.writeheader();w.writerows(r)
conf=json.loads((root/'speed6/config.json').read_text())
r=read(root/'speed6/runs.csv')
idx={(a['key'],a['name'],a['mode']):a for a in r}
assert len(idx)==len(r)==552
old={(a['key'],a['model']):a for a in read('original/loss_runs.csv')+read('refit/runs.csv')}
res=[];paired=[]
for split in ['test','heldout','combined']:
 keys=[x['key'] for x in conf['test'] if split in [x['split'],'combined']]
 def val(k,n,f='epe_dynamic',m='adaptive'):return float(idx[k,n,m][f])
 def orig(k,n):return float(old[k,n]['epe_dynamic'])
 def rescue(k,e):return orig(k,'A')>.2 and e<=.2 and orig(k,'A')-e>=.1
 rec=[k for k in keys if rescue(k,orig(k,'B500'))]
 print(split,'identical old L6',sum(val(k,'L6')==orig(k,'L6_old') for k in keys))
 for k in keys:
    assert all(len(set(a[f] for a in r if a['key']==k))==1 for f in ['seed','points','dynamic_points','source_points','target_points'])
 for n in conf['names']:
    def mean(f,m='adaptive',name=n):return st.mean(val(k,name,f,m) for k in keys)
    t=sorted(val(k,n,'total_seconds') for k in keys);q=.95*(len(t)-1)
    row=dict(split=split,name=n,pairs=len(keys),ms=mean('loop_ms','fixed'),fixed_s=mean('total_seconds','fixed'),fixed_dynamic=mean('epe_dynamic','fixed'),dynamic=mean('epe_dynamic'),static=mean('epe_static'),overall=mean('epe_all'),seconds=mean('total_seconds'),p95=t[int(q)]+(t[math.ceil(q)]-t[int(q)])*(q-int(q)),steps=mean('steps'),rescued=sum(rescue(k,val(k,n)) for k in rec),recoverable=len(rec),time_saved_pct=100*(1-mean('total_seconds')/mean('total_seconds','adaptive','L6')),faster_pairs=sum(val(k,n,'total_seconds')<val(k,'L6','total_seconds') for k in keys))
    row={f:round(v,6) if isinstance(v,float) else v for f,v in row.items()}
    print(*row.values());res.append(row)
    if split!='combined':
        for k in keys:
            paired.append(dict(split=split,key=k,name=n,delta_dynamic=val(k,n)-val(k,'L6'),delta_seconds=val(k,n,'total_seconds')-val(k,'L6','total_seconds'),delta_steps=val(k,n,'steps')-val(k,'L6','steps')))
for name,data in [('summary.csv',res),('paired.csv',paired)]:
 if not Path(name).exists():write(name,data)
 else:
    orig=read(name)
    assert len(orig)==len(data)
    for a,b in zip(orig,data):
        for k,v in b.items():
            if isinstance(v,str):assert a[k]==v
            else:assert abs(float(a[k])-v)<1e-6
print('Verified 552 runs, summary and paired differences')

cap=[x for x in r if x['mode']=='adaptive' and x['steps']=='500']
print('500 matches',sum(a['flow_sha']==idx[a['key'],a['name'],'fixed']['flow_sha'] for a in cap),len(cap))
for a in r:
 assert (a['tf32']=='True')==('S1' in a['name'])
 assert (a['bf16']=='True')==('S2' in a['name'])
 assert (a['fused']=='True')==('S3' in a['name'])
 assert a['seed']=='42069'
print('settings passed')

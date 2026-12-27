from pathlib import Path
import csv,json,hashlib,sys,re,statistics
import numpy as np
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def table(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,r):
 with (Path('results')/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=r[0]);w.writeheader();w.writerows(r)
out=Path('results')
pairs=table(out/'manifest.csv')
runs=table(out/'per_run.csv')
assert len(pairs)==120 and len(runs)==240
assert len(list(Path('../fastnsf_adaptive/results/dt_cache').glob('*.pt')))==63
assert not list(Path('new').glob('*/dt_cache/*.pt'))
decisions=[]
for m in sorted(set(r['model'] for r in runs)):
 a=[r for r in runs if r['model']==m]
 assert len(a)==60
 decisions.append(dict(model=m,n=len(a),continued=sum(int(r['continued']=='True') for r in a),steps=statistics.mean(float(r['steps']) for r in a)))
for k in {r['key'] for r in runs}:
 a=[r for r in runs if r['key']==k]
 assert len(a)==16 and len({r['dt_sha256'] for r in a})==1
write('continuation.csv',decisions)
q=[]
for d in sorted(Path('raw').iterdir()):
 quality=d/'quality.json'
 rows=read(d/'verified.json')
 a=read(quality) if quality.exists() else rows
 q.append(dict(scene=d.name,checked=len(a),no_dynamic=sum(not x['dynamic'] for x in a),selected=len(rows),min_score=min(x['scored'] for x in rows),min_dyn=min(x['dynamic'] for x in rows),min_valid=min(x['valid_ratio'] for x in rows),mean_dynamic_m=statistics.mean(x['mean_dynamic_m'] for x in rows)))
write('quality.csv',q)
lines=Path('batch4.log').read_text().splitlines()
rec=[]
for l in lines:
 if l.startswith('BEGIN '):
  _,s,b=l.split()
 if l.startswith('SAMPLES '):
  _,n,v=l.split()
 if l.startswith('END '):
  _,t,e=l.split()
  assert s==t
  rec.append(dict(scene=s,before_free_bytes=b,pre_cleanup_free_bytes=v,after_free_bytes=e,samples=n))
assert len(rec)==8
write('disk.csv',rec)
with (out/'evidence.sha256').open('w') as f:
 for pattern in ['raw/*/*.h5','raw/*/*.json','data/*.h5','new/*/*.json','new/*/runs/*/*','results/runs/*/*','dt_cache/*.pt','*.pkl','*.log','*.py','*.sh','combined.json','masks.zip','dataprocess/*.py','src/utils/*.py']:
  for p in sorted(Path('.').glob(pattern)):
   if p.is_file():print(sha(p),p,file=f)
print('VERIFIED',len(runs))

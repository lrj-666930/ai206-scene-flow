from extract import *
import os
import adaptive as base,inspect,csv,shutil,hashlib
def read(p):return json.loads(p.read_bytes())
def samples(out):
 src=inspect.getsource(base.train).split(" dump(out/")[0]
 env=dict(vars(base))
 exec(src+" return samples\n",env)
 return env['train'](out,None)
def check(p,row,seed):
 m=read(p/'metrics.json')
 assert m['steps']==500 and m['seed']==seed and m['scene']==row['scene'] and m['key']==row['key']
 assert m['dynamic_points']==row['dynamic'] and np.isfinite(m['epe_dynamic'])
 trace=list(csv.DictReader((p/'trace.csv').open(encoding='utf-8-sig')))
 assert int(trace[-1]['step'])==500 and all(np.isfinite(float(x['loss'])) for x in trace)
 assert isinstance(read(p/'decisions.json'),list)
 with np.load(p/'prediction.npz') as z:
  assert z['residual_flow'].shape==(len(z['source_indices']),3) and np.isfinite(z['residual_flow']).all() and int(z['best_step'])==m['best_step']
 return m
def disk():return shutil.disk_usage('.').free
def run(prefix,pilot=False):
 assert prefix in ids.values()
 d,=Path('raw').glob(prefix+'*')
 rows=read(d/'verified.json')
 assert len(rows)==len(set(x['key'] for x in rows))==12
 out=Path('new')/prefix
 out.mkdir(parents=True,exist_ok=True)
 print('BEGIN',prefix,disk(),flush=True)
 metrics=[]
 for row in rows[:1] if pilot else rows:
  assert row['scene']==d.name and row['split']=='train'
  c=None
  for seed in (42069,42070):
   name=f"{row['key']}_{seed}_trajectory"
   p=out/'runs'/name
   if not p.exists():
    if c is None:
     assert disk()>4*1024**3
     c=base.load_pair(row);base.prepare_dt(c,out)
    import tempfile
    tmp=Path(tempfile.mkdtemp(dir=out))
    base.run(c,'trajectory',seed,tmp,cap=500,profile=True)
    check(tmp/'runs'/name,row,seed)
    p.parent.mkdir(exist_ok=True)
    (tmp/'runs'/name).rename(p)
   metrics.append(check(p,row,seed))
   print(name,metrics[-1]['epe_dynamic'],flush=True)
  assert metrics[-1]['dt_sha256']==metrics[-2]['dt_sha256']
 data=samples(out)
 assert data and all(len(x['features'])==19 and len(x['gains'])==3 and np.isfinite(x['features']+x['gains']).all() for x in data)
 print('SAMPLES',len(data),disk(),flush=True)
 if pilot:return
 assert len(metrics)==24
 for name,obj in [('samples',data),('metrics',metrics)]:
  save(out/(name+'.json'),json.dumps(obj,allow_nan=False).encode())
  assert read(out/(name+'.json'))==obj
 os.sync()
 assert samples(out)==data
 save(out/'complete.json',json.dumps(dict(count=len(data),trajectories=24)).encode())
 os.sync()
 for row in rows:
  cache=out/'dt_cache'/(row['key']+'.pt')
  assert cache.resolve().parent==(Path.cwd()/'new'/prefix/'dt_cache') and not cache.is_symlink()
  if cache.exists():cache.unlink()
 print('END',prefix,disk(),flush=True)
if __name__=='__main__':
 for prefix in sys.argv[1:]:run(prefix,prefix=='00a6ffc1' and os.getenv('PILOT')=='1')

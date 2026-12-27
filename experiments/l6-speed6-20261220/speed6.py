import sys,shutil,gc,os,json,csv,hashlib
from pathlib import Path
root=Path.cwd()
ref=root/'refit'
out=root/'speed6'
code=out/'code'
if not code.exists():shutil.copytree(ref/'code',code)
s=(ref/'code/accelerated.py').read_text()
s=s.replace('flow = net(p.unsqueeze(0)).squeeze(0)','flow = forward(net,p)').replace('weight_decay=0)','weight_decay=0,fused=True if FUSED else None)\n        assert bool(optimizer.defaults["fused"])==FUSED').replace('deferred = variant', 'deferred = FIXED and step>3 or (not FIXED and variant').replace('ctl.base_stop is not None','ctl.base_stop is not None)').replace('action = ctl.observe(step,stopped)',"action = 'none' if FIXED else ctl.observe(step,stopped)").replace('if step%10==0:', 'if not FIXED and step%10==0:').replace('                flow, dist, loss = graph.run()',"""                if FIXED and step==4: start_loop=time.perf_counter()
                flow, dist, loss = graph.run()""").replace('        if history_gpu is not None:', '''        if FIXED:
            base.sync()
            loop_ms=(time.perf_counter()-start_loop)*1000/497
        if history_gpu is not None:''').replace('method=variant,seed=seed','loop_ms=loop_ms if FIXED else None,method=variant,seed=seed')
s+="""
def forward(net,p):
    if not BF:return net(p.unsqueeze(0)).squeeze(0)
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        y=net(p.unsqueeze(0)).squeeze(0)
        assert y.dtype==torch.bfloat16
    return y.float()
"""
(code/'accelerated.py').write_text(s)
sys.path.insert(0,str(code))
from run_controls import *
import accelerated as ac
torch.set_num_threads(4)
conf=read(ref/'setup.json')
ac.WC,ac.WS=conf['weights']['L6']
path=Path('E_mlp.pkl')
assert sha(path)=='92364f21d68e47b24f6982cd81f74c4d734cc84bc95ca1484be0ffff0ab4142c'
policy=pickle.loads(path.read_bytes())
default=torch.get_float32_matmul_precision()
print('GPU',torch.cuda.get_device_name(),torch.__version__,default,torch.cuda.is_bf16_supported())
assert default=='highest' and torch.cuda.is_bf16_supported()
names=['L6','S1','S2','S3','S1+S3','S2+S3']
def run1(name,fixed):
 ac.BF='S2' in name
 ac.FUSED='S3' in name
 ac.FIXED=fixed
 torch.set_float32_matmul_precision('high' if 'S1' in name else default)
 assert torch.backends.cuda.matmul.allow_tf32==('S1' in name)
 enabled=torch.backends.cuda.matmul.allow_tf32
 try:
    p,m,d,_=ac.accelerated(c,'G3',42069,policy)
 finally:
    torch.set_float32_matmul_precision(default)
 assert np.isfinite(p).all() and m['steps']==m['updates']+1
 if fixed:assert not d and m['steps']==500 and m['graph_replays']==497
 score,_=base.score(p,c)
 m.update(score)
 m.update(name=name,mode='fixed' if fixed else 'adaptive',tf32=enabled,bf16=ac.BF,fused=ac.FUSED,flow_sha=hashlib.sha256(p.tobytes()).hexdigest())
 return m,d

dump(out/'config.json',dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,seed=42069,weight=sha(path),default=default,loss=[ac.WC,ac.WS],test=conf['test'],names=names))
rows=[]
prev={a['key']:a for a in csv.DictReader((ref/'runs.csv').open(encoding='utf-8-sig')) if a['model']=='L6_old'}
for i,r in enumerate(conf['test']):
 # Keep ego compensation, GT and scoring masks independent of the last variant.
 torch.set_float32_matmul_precision('highest')
 assert not torch.backends.cuda.matmul.allow_tf32
 c=load(r,root);c['modified']=True
 cases=[(n,b) for n in names for b in (False,True)]
 if i==0:
    for n in names:
        m,d=run1(n,True)
        print('warm',n,m['loop_ms'],m['epe_dynamic'])
        gc.collect();torch.cuda.empty_cache()
    run1('L6',False)
 random.Random(int(r['a'])+42069).shuffle(cases)
 for n,b in cases:
    f=out/(r['key']+'_'+n+'_'+str(int(b))+'.json')
    if not f.exists():
        m,d=run1(n,b)
        if not b and n=='L6':
            print('baseline',m['steps'],prev[r['key']]['steps'],m['epe_dynamic']-float(prev[r['key']]['epe_dynamic']))
        dump(f,dict(metrics=m,decisions=d))
    rows.append(read(f)['metrics'])
 print('PAIR',i+1,len(rows),r['key'])
 csvout(out/'runs.csv',rows)
 del c
 gc.collect();torch.cuda.empty_cache()
assert len(rows)==552
print('COMPLETE')

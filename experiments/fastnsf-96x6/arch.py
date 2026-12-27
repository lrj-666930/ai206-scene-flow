from pathlib import Path
import os,sys,csv,gc,shutil,hashlib
src=Path.cwd()
os.chdir('../final3')
out=Path('architectures');out.mkdir(exist_ok=True)
code=out/'code'
if not code.exists():shutil.copytree(src/'speed6/code',code)
s=(src/'speed6/code/accelerated.py').read_text().replace("            if reason=='M1_stop' or step==500: break","""            if LOCAL and step in (20,40):SNAP[step]=best_flow.detach().clone()
            if reason=='M1_stop' or step==500: break""").replace('        prediction = best_flow.detach()',"""        if LOCAL and step>=40:
            SNAP[step]=best_flow
            frozen=freeze('ALL2',p,dt,step)
            best_flow=torch.where(frozen[:,None],SNAP[20],best_flow)
        prediction = best_flow.detach()""")
assert 'torch.where(frozen' in s
s=s.replace('filter_size=128','filter_size=WIDTH').replace('layer_size=8','layer_size=DEPTH')
(code/'accelerated.py').write_text(s)
sys.path.insert(0,str(code.resolve()))
from run_controls import *
import accelerated as ac
torch.set_num_threads(4)
torch.set_float32_matmul_precision('highest')
ac.WC,ac.WS=.05,.005
ac.FIXED=ac.FUSED=False
params={'ALL2':(.1,.2,.02)}
def freeze(mode,p,dt,t):
 end=ac.SNAP[t]
 if mode=='L6+S2' or t<20 or (mode!='P1' and t<40):return None
 early=ac.SNAP[20]
 norm=lambda x:torch.linalg.vector_norm(x,dim=1)
 if mode=='P1':return norm(early)<.05
 mid=ac.SNAP[40]
 xy=torch.floor(p[:,:2]/2).long()
 _,idx,cnt=torch.unique(xy[:,0]*1024+xy[:,1],return_inverse=True,return_counts=True)
 perm=idx.argsort(stable=True)
 def mean(v):return torch.segment_reduce(v[perm],'mean',lengths=cnt,unsafe=True)
 M,R,C=params[mode]
 frozen=(cnt>=20)&(mean(norm(mid))<M)&(mean(dt.torch_bilinear_distance(p+mid))<R)&(mean(norm(mid-early))<C)
 if mode in params:frozen &= mean(norm(end))<=.15
 return frozen[idx]
ac.freeze=freeze

w=src/'E_mlp.pkl'
assert sha(w)=='92364f21d68e47b24f6982cd81f74c4d734cc84bc95ca1484be0ffff0ab4142c'
model=pickle.loads(w.read_bytes())
pairs=list(csv.DictReader(open('manifests/pairs.csv')))
assert len(pairs)==30
assert sha(Path('manifests/pairs.csv'))=='3c63dac5746e8ba6dacd1f9a3f6752a3a3dd14e50963769b07b1a244f28f3f92'
arch=['128x8','112x8','96x8','80x8','64x8','128x7','128x6','128x5','128x4','96x6']
names=['A']+arch+[x+'_500' for x in arch]
dump(out/'freeze.json',dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,names=names,seed=SEEDS,sha=sha(w),pairs=sha(Path('manifests/pairs.csv')),params=params,loss=[ac.WC,ac.WS],reactivate=.15,script=sha(Path(__file__))))
def call(n,seed,export=False):
 ac.SNAP={}
 ac.LOCAL=ac.BF=c['modified']=n!='A'
 ac.FIXED=n.endswith('_500')
 if n!='A':ac.WIDTH,ac.DEPTH=map(int,n.split('_')[0].split('x'))
 p,m,d,_=one(c,'A' if n=='A' else 'G3',seed,model)
 assert np.isfinite(p).all()
 row={k:m[k] for k in ['key','scene','seed','steps','total_seconds','epe_all','epe_dynamic','epe_static','points','dynamic_points']}
 if ac.FIXED:assert m['steps']==500 and m['graph_replays']==497
 row.update(loop_ms=m.get('loop_ms'),controller=m.get('controller_seconds'),setup=m['setup_seconds'],capture=m['capture_seconds'],name=n,city=r['city'],flow_hash=hashlib.sha256(p.tobytes()).hexdigest())
 if export and n in ('A','96x6'):
    dest=out/'predictions'
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/f"{r['key']}_{seed}_{n}.npz",prediction=p,ego_points=c['p'].detach().cpu().numpy(),source_indices=c['indices'])
 return row,d
rows=[]
for i,r in enumerate(pairs):
 c=base.load_pair(r)
 base.prepare_dt(c,Path('/root/final3cache'))
 if i==0:
    for n in names[:11]:call(n,42069)
    print('warm')
 for seed in SEEDS:
    order=names.copy();random.Random(seed+int(r['a'])).shuffle(order)
    for j,n in enumerate(order):
        if j%5==0:gc.collect();torch.cuda.empty_cache()
        f=out/'records'/(r['key']+'_'+str(seed)+'_'+n+'.json')
        if not f.exists():
            row,d=call(n,seed,export=True)
            dump(f,dict(row=row,decisions=d))
        rows.append(read(f)['row'])
    print(i,seed,r['key'],rows[-1]['dynamic_points'],[x['steps'] for x in rows[-21:]])
    csvout(out/'runs.csv',rows)
 del c
 gc.collect();torch.cuda.empty_cache()
assert len(rows)==1260
print('COMPLETE')

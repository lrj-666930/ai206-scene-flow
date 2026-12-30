from pathlib import Path
import os,sys,csv,gc,shutil,hashlib
import argparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'gpu'))
ap=argparse.ArgumentParser()
ap.add_argument('group',choices=['pairs','validation10'])
ap.add_argument('--root',type=Path,default=Path('runtime'))
ap.add_argument('--first',action='store_true')
ap.add_argument('--model',type=Path,default=HERE/'source/E_mlp.pkl')
args=ap.parse_args()
root=args.root.resolve()
if args.first:root=root/'smoke'
out=root/args.group
pairs=list(csv.DictReader((HERE/(args.group+'.csv')).open(encoding='utf-8-sig')))
if args.first:pairs=pairs[:1]
for r in pairs:
 r['path']=str(root/'data'/(r['scene']+'.h5'))
 r.setdefault('city','')
 assert Path(r['path']).is_file(),r['path']
import random,pickle
from run_gpu import execute,read,dump,sha,csvout,base,np,torch
SEEDS=[42069,42070]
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


if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA with BF16 required')
w=args.model
if w.resolve()==(HERE/'source/E_mlp.pkl').resolve():
 assert sha(w)=='92364f21d68e47b24f6982cd81f74c4d734cc84bc95ca1484be0ffff0ab4142c'
model=pickle.loads(w.read_bytes())
names=['A','96x6']
out.mkdir(parents=True,exist_ok=False)
dump(out/'freeze.json',dict(frame='ego_up_lidar_v1',gpu=torch.cuda.get_device_name(),torch=torch.__version__,names=names,seed=SEEDS,sha=sha(w),pairs=sha(HERE/(args.group+'.csv')),params=params,loss=[ac.WC,ac.WS],reactivate=.15,script=sha(Path(__file__)),frame_count=len(pairs),threshold_m=.05,window=160,cap=500,model='L6+BF16+ALL2 96x6'))
def reset():
 torch.set_float32_matmul_precision('highest')
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
def call(n,seed,export=False):
 reset()
 ac.WIDTH,ac.DEPTH=(96,6) if n=='96x6' else (128,8)
 ac.SNAP={}
 ac.LOCAL=ac.BF=c['modified']=n!='A'
 ac.FIXED=n.endswith('_500')
 if n!='A':ac.WIDTH,ac.DEPTH=map(int,n.split('_')[0].split('x'))
 p,m,d,_=execute(c,'A' if n=='A' else 'G3',seed,None if n=='A' else model)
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
 reset()
 c=base.load_pair(r)
 base.prepare_dt(c,out)
 if i==0 and args.group=='pairs':
    for n in names:call(n,42069)
    print('warm')
 for seed in SEEDS:
    order=names.copy()
    if args.group=='pairs':
        random.Random(seed+int(r['a'])).shuffle(order)
        gc.collect();torch.cuda.empty_cache()
    for j,n in enumerate(order):
        f=out/'records'/(r['key']+'_'+str(seed)+'_'+n+'.json')
        if not f.exists():
            row,d=call(n,seed,export=True)
            dump(f,dict(row=row,decisions=d))
        rows.append(read(f)['row'])
    print(i,seed,r['key'],rows[-1]['dynamic_points'],[x['steps'] for x in rows[-2:]])
    csvout(out/'runs.csv',rows)
 del c
 gc.collect();torch.cuda.empty_cache()
 (out/'dt_cache'/(r['key']+'.pt')).unlink(missing_ok=True)
assert len(rows)==len(pairs)*4
print('COMPLETE')

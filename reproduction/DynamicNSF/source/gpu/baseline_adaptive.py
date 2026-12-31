"""FastNSF adaptive stopping. GT is confined to offline labels and evaluation.

Pinned OpenSceneFlow 72d2672. Unmodified DT / Neural_Prior / EarlyStopping
classes are loaded with AST to avoid unrelated optional model dependencies.
"""
import argparse,ast,csv,hashlib,json,time,random,pickle,os
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
import FastGeodis

ROOT=Path(__file__).resolve().parent
DEVICE='cuda:0'
HORIZONS=[20,80,160]
FEATURES=['iteration','loss','loss_drop_10','loss_std_10','dist_mean','dist_q90',
 'flow_mean','flow_q90','flow_change','group_dist_max','group_dist_q90',
 'group_flow_min','group_flow_q50','log_points','log_groups',
 'probe_gain','probe_ratio','probe_scale','probe_direction']

def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False))

def csvout(p,rows):
 if not rows:return
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def classes():
 env=dict(torch=torch,nn=nn,F=F,FastGeodis=FastGeodis)
 for name,wanted in [('fastnsf.py',{'DT'}),('nsfp_module.py',{'Neural_Prior','EarlyStopping'})]:
  path=ROOT/'upstream'/name;tree=ast.parse(path.read_text())
  nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in wanted]
  assert len(nodes)==len(wanted)
  exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
 return env['DT'],env['Neural_Prior'],env['EarlyStopping']

def sync():torch.cuda.synchronize()

def seedall(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def inventory(data,out,train_n=12,val_n=8,test_n=31):
 files=sorted(Path(data).glob('*.h5'));assert len(files)>=4,'Four independent scenes required for primary experiment'
 # Freeze by scene identity, never by EPE. Both original train scenes train;
 # second published validation scene validates; original failure scene tests.
 special='25e5c600-36fe-3245-9cc0-40ef91620c22'
 names=[f.stem for f in files];assert special in names
 val='3b3570b4-7b0b-3268-a571-b0889dbf40b6'
 rows=[];inv=[]
 for f in files:
  split='test' if f.stem==special else 'val' if f.stem==val else 'train'
  with h5py.File(f) as h:
   keys=sorted(h,key=int);pairs=[]
   for i,k in enumerate(keys[:-1]):
    s=h[k]
    if 'flow' in s and 'eval_mask' in s and np.asarray(s['eval_mask']).any():pairs.append((k,keys[i+1]))
   inv.append(dict(scene=f.stem,split=split,frames=len(keys),eligible_pairs=len(pairs),bytes=f.stat().st_size,fields=list(h[keys[0]])))
   n={'train':train_n,'val':val_n,'test':test_n}[split]
   chosen=sorted(set(np.linspace(0,len(pairs)-1,min(n,len(pairs))).round().astype(int)))
   # Include known failure frame pairs by timestamp, without selecting on new outcomes.
   if split=='test':
    for stamp in ['315966113460081000','315966107460266000']:
     chosen+= [j for j,p in enumerate(pairs) if p[0]==stamp]
   for j in sorted(set(chosen)):
    a,b=pairs[j];rows.append(dict(scene=f.stem,split=split,a=a,b=b,key=f'{f.stem[:8]}_{a}',path=str(f)))
 dump(out/'inventory.json',inv);dump(out/'split.json',rows)
 return rows

def load_pair(row):
 with h5py.File(row['path']) as h:
  if h.attrs.get('frame')!='ego_up_lidar_v1':raise ValueError('Rebuild stale H5 with prepare.py')
  s,t=h[row['a']],h[row['b']]
  x=s['lidar'][:,:3].astype('float32');q=t['lidar'][:,:3].astype('float32')
  eg=s['ego_motion'][:].astype('float32');gt=s['flow'][:].astype('float32')
  g0=s['ground_mask'][:].ravel().astype(bool);g1=t['ground_mask'][:].ravel().astype(bool)
  valid=s['flow_is_valid'][:].ravel().astype(bool)
  if 'eval_mask' in s:valid &= s['eval_mask'][:].ravel().astype(bool)
  ids=s['flow_instance_id'][:].ravel()
 lo=np.array([-51.2,-51.2,-3]);hi=np.array([51.2,51.2,3])
 source=~g0&np.isfinite(x).all(1)&((x>=lo)&(x<=hi)).all(1)
 target=~g1&np.isfinite(q).all(1)&((q>=lo)&(q<=hi)).all(1)
 score=valid&np.isfinite(gt).all(1)&(np.linalg.norm(x[:,:2],axis=1)<=35)&source
 xt=torch.tensor(x[source],device=DEVICE);et=torch.tensor(eg,device=DEVICE)
 p=xt@et[:3,:3].T+et[:3,3];residual=gt[source]-(p.cpu().numpy()-x[source])
 return dict(p=p,q=torch.tensor(q[target],device=DEVICE),gt=residual,score=score[source],
  dynamic=np.linalg.norm(residual,axis=1)>=.05,ids=ids[source],indices=np.flatnonzero(source),row=row)

def score(pred,c):
 e=np.linalg.norm(pred-c['gt'],axis=1);m=c['score'];d=c['dynamic']
 def avg(mask):return float(e[mask].mean()) if mask.any() else None
 metrics=dict(epe_all=avg(m),epe_dynamic=avg(m&d),epe_static=avg(m&~d),points=int(m.sum()),dynamic_points=int((m&d).sum()))
 objects=[]
 for idx in np.unique(c['ids'][m]):
  mask=m&(c['ids']==idx)
  if idx<=0 or mask.sum()<20:continue
  objects.append(dict(instance=int(idx),points=int(mask.sum()),epe=avg(mask),dynamic_epe=avg(mask&d),gt_motion=float(np.linalg.norm(c['gt'][mask],axis=1).mean())))
 return metrics,objects

def prepare_dt(c,out):
 """Persist the exact GT-free reference grid, independent of the result folder."""
 import tempfile
 from importlib.metadata import version

 row=c['row']
 p,q=c['p'],c['q']
 mn=torch.floor(torch.minimum(p.min(0).values,q.min(0).values)*10-1)/10
 mx=torch.ceil(torch.maximum(p.max(0).values,q.max(0).values)*10+1)/10
 # DT receives only q, bounds and grid factor. Do not key on labels or predictions.
 spec=dict(frame='ego_up_lidar_v1',scene=row['scene'],a=row['a'],b=row['b'],
           grid_factor=10,minimum=mn.tolist(),maximum=mx.tolist(),
           target_sha256=hashlib.sha256(q.detach().cpu().contiguous().numpy()).hexdigest(),
           fastgeodis=version('FastGeodis'),
           code_sha256=hashlib.sha256((ROOT/'upstream/fastnsf.py').read_bytes()).hexdigest())
 digest=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
 cache=Path(os.environ.get('DYNAMICNSF_DT_CACHE',ROOT.parent/'runtime'/'dt_cache')).expanduser().resolve()
 cache.mkdir(parents=True,exist_ok=True)
 path=cache/f'{row["key"]}-{digest}.pt'
 shape=tuple((((mx-mn)*10).ceil().int()+2).tolist())
 created=False
 if not path.exists():
  DT,_,_=classes()
  seedall(12345)
  grid=DT(q,mn,mx,10,DEVICE).D.detach().cpu().contiguous()
  if grid.shape!=shape or grid.dtype!=torch.float32 or not torch.isfinite(grid).all():
   raise ValueError(f'Invalid new DT: {path}')
  checksum=hashlib.sha256(grid.numpy()).hexdigest()
  # Publish only complete files. If concurrent runs race, both use the first grid.
  with tempfile.NamedTemporaryFile(dir=cache,suffix='.tmp') as tmp:
   torch.save(dict(spec=spec,grid=grid,sha256=checksum),tmp)
   tmp.flush()
   os.fsync(tmp.fileno())
   try:
    os.link(tmp.name,path)
    created=True
   except FileExistsError:
    pass
  del grid
 try:
  entry=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
  grid=entry['grid']
  if entry['spec']!=spec or grid.dtype!=torch.float32 or grid.shape!=shape:
   raise ValueError('DT metadata mismatch')
  checksum=hashlib.sha256(grid.contiguous().numpy()).hexdigest()
  if checksum!=entry['sha256']:
   raise ValueError('DT checksum mismatch')
 except Exception as exc:
  raise ValueError(f'Invalid DT cache {path}. Move this file aside or select another DYNAMICNSF_DT_CACHE.') from exc
 c['dt_ref']=grid.to(DEVICE)
 action='created' if created else 'reused'
 dump(out/'dt_manifest'/f'{row["key"]}.json',dict(file=path.name,sha256=checksum,action=action,inputs=spec))
 print('DT',action,row['key'],checksum,flush=True)

class Observer:
 """No GT arguments. Fixed 2m XY spatial cells, not labelled instances."""
 def __init__(self,p):
  xy=np.floor(p.detach().cpu().numpy()[:,:2]/2).astype(int)
  _,g=np.unique(xy,axis=0,return_inverse=True);counts=np.bincount(g)
  selected=np.flatnonzero(counts>=20)
  self.groups=[torch.tensor(np.flatnonzero(g==j)[np.linspace(0,counts[j]-1,min(32,counts[j])).astype(int)],device=DEVICE) for j in selected]
  self.idx=torch.linspace(0,len(p)-1,min(2048,len(p)),device=DEVICE).long()
  self.previous=None
 @torch.no_grad()
 def extract(self,p,flow,dist,dt,losses,it,probe):
  sample=flow[self.idx];norm=sample.norm(dim=1)
  change=0. if self.previous is None else float((sample-self.previous).norm(dim=1).mean())
  self.previous=sample.clone()
  gd=torch.stack([dist[g].mean() for g in self.groups]);gf=torch.stack([flow[g].norm(dim=1).mean() for g in self.groups])
  recent=np.array(losses[-10:]);gain=ratio=scale=direction=0.
  if probe and len(self.groups):
   # Worst current geometric residuals, selected without GT.
   top=torch.topk(gd,min(8,len(gd))).indices.tolist()
   shifts=torch.tensor([[s*dx,s*dy,0] for s in [.1,.5] for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]],device=DEVICE)
   probes=[]
   for j in top:
    y=p[self.groups[j]]+flow[self.groups[j]]
    values=dt.torch_bilinear_distance((y[None]+shifts[:,None]).reshape(-1,3)).reshape(8,-1).mean(1)
    best=int(values.argmin());improve=float(gd[j]-values[best])
    probes.append((improve,improve/(float(gd[j])+1e-6),.1 if best<4 else .5,best%4))
   gain,ratio,scale,direction=max(probes,key=lambda x:x[0])
  v=[it,losses[-1],float(recent[0]-recent[-1]),float(recent.std()),float(dist[self.idx].mean()),float(torch.quantile(dist[self.idx],.9)),
     float(norm.mean()),float(torch.quantile(norm,.9)),change,float(gd.max()),float(torch.quantile(gd,.9)),float(gf.min()),float(gf.median()),
     float(np.log1p(len(p))),float(np.log1p(len(self.groups))),gain,ratio,scale,direction]
  return np.asarray(v,dtype=np.float64)

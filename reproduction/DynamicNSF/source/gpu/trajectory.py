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
  if h.attrs.get('frame')!='ego_up_lidar_v1':raise ValueError('Rebuild stale H5')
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
 """One fixed, GT-independent DT per pair; charge fresh construction per run."""
 DT,_,_=classes();path=out/'dt_cache'/f'{c["row"]["key"]}.pt';path.parent.mkdir(exist_ok=True)
 if path.exists():
  c['dt_ref']=torch.load(path,map_location=DEVICE,weights_only=True);return
 p,q=c['p'],c['q'];seedall(12345)
 mn=torch.floor(torch.minimum(p.min(0).values,q.min(0).values)*10-1)/10
 mx=torch.ceil(torch.maximum(p.max(0).values,q.max(0).values)*10+1)/10
 dt=DT(q,mn,mx,10,DEVICE);c['dt_ref']=dt.D
 torch.save(dt.D.cpu(),path)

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

def run(c,mode,seed,out,cap=500,policy=None,threshold=.05,rule=None,profile=False,predict=True):
 DT,Net,Early=classes();seedall(seed)
 p,q=c['p'],c['q'];sync();start=time.perf_counter()
 net=Net(filter_size=128,act_fn='relu',layer_size=8).to(DEVICE);net.init_weights()
 optimizer=torch.optim.Adam(net.parameters(),lr=.008,weight_decay=0)
 mn=torch.floor(torch.minimum(p.min(0).values,q.min(0).values)*10-1)/10
 mx=torch.ceil(torch.maximum(p.max(0).values,q.max(0).values)*10+1)/10
 dt=DT(q,mn,mx,10,DEVICE)
 # CUDA geodesic transform is nondeterministic. All methods consume the
 # same fixed map. Fresh construction cost is still included equally.
 dt.D=c['dt_ref'];sync();setup=time.perf_counter()-start
 # Save initialization fingerprint for all comparisons.
 init_hash=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in net.state_dict().values())).hexdigest()
 dt_hash=hashlib.sha256(dt.D.detach().cpu().numpy().tobytes()).hexdigest()
 early=Early(patience=10,min_delta=5e-5);losses=[];best=float('inf');best_flow=None;best_step=0
 # Observer is created only when original early stopping first requests a stop.
 # Historical flow change thereafter uses successive decision observations.
 observer=None;decisions=[];trace=[];check_time=0.;base_stop=None;deadline=0;last_check=0;previous_sample=None
 limit=5000 if mode=='A' else cap;sync();loop_start=time.perf_counter()
 for step in range(1,limit+1):
  optimizer.zero_grad();flow=net(p.unsqueeze(0)).squeeze(0)
  dist=dt.torch_bilinear_distance(p+flow);loss=dist.mean();value=float(loss.detach());losses.append(value)
  if not np.isfinite(value):raise RuntimeError('Nonfinite optimization loss')
  if value<=best:
   best=value;best_flow=flow.detach().clone();best_step=step
  stop=early.step(loss.detach())
  if stop and base_stop is None:base_stop=step
  at_check=(stop and deadline==0) or (deadline>0 and step>=last_check+20)
  if profile and (step%10==0 or at_check or step==limit):
   met,objs=score(best_flow.cpu().numpy(),c)
   vehicle={f'epe_vehicle_{i}':next((o['dynamic_epe'] for o in objs if o['instance']==i),None) for i in [81,52]}
   trace.append(dict(step=step,best_step=best_step,loss=value,best_loss=best,motion=float(best_flow.norm(dim=1).mean()),**met,**vehicle))
  if mode=='A' and stop:break
  if (mode in ['C','D','E_tree','E_mlp','E_noprobe','trajectory'] or mode.startswith('E_tree_t')) and at_check:
   sync();t=time.perf_counter()
   if observer is None:
    observer=Observer(p);observer.previous=previous_sample
   feat=observer.extract(p,flow.detach(),dist.detach(),dt,losses,step,probe=mode not in ['C','E_noprobe'])
   if mode=='trajectory':
    met,_=score(best_flow.cpu().numpy(),c)
    decisions.append(dict(step=step,features=feat.tolist(),**met))
    deadline=cap;last_check=step
   elif step<deadline:
    decisions.append(dict(step=step,action='committed_continue',deadline=deadline,features=feat.tolist()));last_check=step
   else:
    if mode in ['C','D']:
     rule=rule or dict(distance=.4,change=.02,probe=.05,ratio=.1)
     flag=feat[9]>rule['distance'] or feat[8]>rule['change']
     if mode=='D':flag=flag or (feat[15]>rule['probe'] and feat[16]>rule['ratio'])
     estimate=None
    else:
     estimate=np.asarray(policy.predict(feat.reshape(1,-1)))[0].reshape(-1).tolist()
     flag=estimate[-1]>threshold
    flag=bool(flag and step<cap)
    decisions.append(dict(step=step,action='continue' if flag else 'stop',predicted_gain=estimate,features=feat.tolist()))
    last_check=step
    if flag:
     deadline=min(cap,step+160);early=Early(patience=10,min_delta=5e-5)
    else:
     sync();check_time+=time.perf_counter()-t;break
   sync();check_time+=time.perf_counter()-t
  if mode not in ['A','B'] and step%10==0:
   idx=torch.linspace(0,len(p)-1,min(2048,len(p)),device=DEVICE).long()
   previous_sample=flow.detach()[idx].clone()
  if step==limit:break
  loss.backward();optimizer.step()
 sync();loop_time=time.perf_counter()-loop_start
 prediction=best_flow.cpu().numpy();metrics,objects=score(prediction,c)
 row=dict(key=c['row']['key'],scene=c['row']['scene'],split=c['row']['split'],mode=mode,seed=seed,
  steps=step,best_step=best_step,base_stop=base_stop,total_seconds=setup+loop_time,setup_seconds=setup,
  loop_seconds=loop_time,check_seconds=check_time,profile=profile,init_sha256=init_hash,dt_sha256=dt_hash,**metrics)
 name=f'{row["key"]}_{seed}_{mode}';folder=out/'runs'/name;folder.mkdir(parents=True,exist_ok=True)
 dump(folder/'metrics.json',row);dump(folder/'decisions.json',decisions);csvout(folder/'trace.csv',trace)
 csvout(folder/'objects.csv',objects)
 if predict:np.savez_compressed(folder/'prediction.npz',residual_flow=prediction,source_indices=c['indices'],best_step=best_step)
 del net,optimizer,dt,flow,dist,loss,best_flow;torch.cuda.empty_cache()
 return row,decisions,trace

def train(out,rows):
 from sklearn.ensemble import HistGradientBoostingRegressor
 from sklearn.multioutput import MultiOutputRegressor
 from sklearn.neural_network import MLPRegressor
 from sklearn.preprocessing import StandardScaler
 from sklearn.pipeline import make_pipeline
 from sklearn.compose import ColumnTransformer
 samples=[]
 for folder in sorted((out/'runs').glob('*_trajectory')):
  met=json.loads((folder/'metrics.json').read_text());dec=json.loads((folder/'decisions.json').read_text())
  if met['split']=='test':continue
  traces=list(csv.DictReader((folder/'trace.csv').open(encoding='utf-8-sig')))
  trace={int(r['step']):r for r in traces}
  # Decisions themselves may not land on multiples of 10, so exact values
  # were appended to trace at every decision. Never substitute an EPE minimum.
  for d in dec:
   if d['epe_dynamic'] is None:continue
   gains=[];future=[]
   for horizon in HORIZONS:
    candidates=[s for s in trace if s<=d['step']+horizon]
    s=max(candidates);e=trace[s]['epe_dynamic']
    if not e:break
    gains.append(float(d['epe_dynamic'])-float(e));future.append(s)
   if len(gains)==3 and d['step']+160<=met['steps']:
    samples.append(dict(key=met['key'],scene=met['scene'],split=met['split'],seed=met['seed'],step=d['step'],features=d['features'],gains=gains,future_steps=future))
 dump(out/'training_samples.json',samples)
 dump(out/'feature_schema.json',dict(names=FEATURES,horizons=HORIZONS,continuation_window=160,check_interval=20,cap=500,
   dynamic_threshold_m=.05,seed=42069,label='current exported dynamic EPE minus future min-DT checkpoint dynamic EPE',
   selection_penalty_m_per_160_steps=.03,scope='scene-independent inputs; no GT or instances'))
 tr=[s for s in samples if s['split']=='train'];va=[s for s in samples if s['split']=='val']
 assert len(tr)>=20 and len(va)>=5,(len(tr),len(va))
 X=np.array([s['features'] for s in tr]);y=np.array([s['gains'] for s in tr])
 xv=np.array([s['features'] for s in va]);yv=np.array([s['gains'] for s in va])
 models={
  'E_tree':MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=7,min_samples_leaf=10,l2_regularization=1,random_state=42069)),
  'E_mlp':make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(32,16),max_iter=600,early_stopping=False,alpha=.1,random_state=42069)),
  'E_noprobe':make_pipeline(ColumnTransformer([('keep','passthrough',list(range(15)))],remainder='drop'),MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=7,min_samples_leaf=10,l2_regularization=1,random_state=42069)))}
 results=[]
 for name,model in models.items():
  if name!="E_mlp":continue
  t=time.perf_counter();model.fit(X,y);seconds=time.perf_counter()-t;pred=model.predict(xv)
  with (out/f'{name}.pkl').open('wb') as f:pickle.dump(model,f)
  np.savez(out/f'{name}_validation.npz',prediction=pred,target=yv)
  # Validation selection balances missed positive gains against continuation
  # count. Full-loop time/accuracy sweep is run separately, not inferred here.
  thresholds=[.02,.05,.1,.2]
  scores=[]
  for threshold in thresholds:
   keep=pred[:,-1]>threshold;utility=np.where(keep,yv[:,-1]-.03,0).mean()
   scores.append(dict(threshold=threshold,utility=float(utility),trigger_rate=float(keep.mean())))
  chosen=max(scores,key=lambda s:s['utility'])['threshold']
  results.append(dict(model=name,training_seconds=seconds,train_samples=len(tr),validation_samples=len(va),validation_mae=float(abs(pred-yv).mean()),threshold=chosen,threshold_candidates=scores))
 # Tune rule thresholds on validation scenes only, using the same gain labels.
 rules={}
 for name in ['C','D']:
  candidates=[]
  distance_grid=sorted(set([.2,.4,.8,1.6]+np.quantile(xv[:,9],[.25,.5,.75,.9,1]).tolist()+[float(xv[:,9].max()+1)]))
  for distance in distance_grid:
   for change in [.01,.05,.2]:
    for probe in ([.03,.1,.3] if name=='D' else [.1]):
     flag=(xv[:,9]>distance)|(xv[:,8]>change)
     if name=='D':flag|=(xv[:,15]>probe)&(xv[:,16]>.1)
     utility=float(np.where(flag,yv[:,-1]-.03,0).mean())
     candidates.append(dict(distance=distance,change=change,probe=probe,ratio=.1,validation_utility=utility))
  rules[name]=max(candidates,key=lambda r:r['validation_utility'])
 dump(out/'rules.json',rules)
 dump(out/'models.json',results);return results

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--stage',choices=['inventory','pilot','trajectories','train','evaluate'],required=True)
 ap.add_argument('--cap',type=int,default=500);ap.add_argument('--seeds',type=int,nargs='+',default=[42069,42070]);ap.add_argument('--train-pairs',type=int,default=12)
 ap.add_argument('--sweep',action='store_true')
 a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
 if a.stage=='inventory':
  rows=inventory(a.data,a.out,a.train_pairs);print(json.dumps(rows,indent=2));return
 rows=json.loads((a.out/'split.json').read_text())
 if a.stage=='train':print(train(a.out,rows));return
 if a.stage=='pilot':rows=[r for r in rows if r['a']=='315966113460081000'][:1] or rows[:1]
 models={};config={};rules={}
 if a.stage=='evaluate':
  config={r['model']:r for r in json.loads((a.out/'models.json').read_text())}
  for name in config:
   with (a.out/f'{name}.pkl').open('rb') as f:models[name]=pickle.load(f)
  if a.sweep:
   for threshold in [.02,.1,.2]:
    name=f'E_tree_t{threshold:g}';models[name]=models['E_tree'];config[name]={'threshold':threshold}
  rules=json.loads((a.out/'rules.json').read_text())
  rows=[r for r in rows if r['split'] in ['val','test']]
  for model in models.values():model.predict(np.zeros((1,len(FEATURES))))
 for pair_index,row in enumerate(rows):
  c=load_pair(row)
  prepare_dt(c,a.out)
  if a.stage=='evaluate' and pair_index==0:
   print('UNTIMED_WARMUP',flush=True)
   run(c,'A',a.seeds[0],a.out/'warmup',cap=a.cap,predict=False)
   run(c,'D',a.seeds[0],a.out/'warmup',cap=160,predict=False)
  for seed in a.seeds:
   modes=['A','B'] if a.stage=='pilot' else ['trajectory'] if a.stage=='trajectories' else ['A','B','C','D','E_tree','E_mlp','E_noprobe']+[n for n in models if n.startswith('E_tree_t')]
   for mode in modes:
    run_out=a.out/'pilot' if a.stage=='pilot' else a.out
    name=f'{row["key"]}_{seed}_{mode}';existing=run_out/'runs'/name/'metrics.json'
    if existing.exists():continue
    print('START',name,flush=True)
    result,_,_=run(c,mode,seed,run_out,cap=a.cap,policy=models.get(mode),threshold=config.get(mode,{}).get('threshold',.05),rule=rules.get(mode),profile=a.stage in ['pilot','trajectories'])
    print('DONE',json.dumps(result),flush=True)
  del c;torch.cuda.empty_cache()
  if a.stage=='trajectories':(a.out/'dt_cache'/(row['key']+'.pt')).unlink(missing_ok=True)

if __name__=='__main__':main()

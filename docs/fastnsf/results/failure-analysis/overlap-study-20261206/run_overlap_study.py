"""AV2 real-data overlap diagnostics. GT is used only for diagnostics/evaluation.
Loads unmodified DT and Neural_Prior class definitions from pinned OpenSceneFlow.
"""
import argparse, ast, csv, gc, hashlib, json, time, sys
from pathlib import Path
import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
import FastGeodis
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCENE='25e5c600-36fe-3245-9cc0-40ef91620c22'
REV='72d2672a5dc74023a63849204c76c4d223734ff4'
CASES=[(81,'315966113460081000','315966113560278000',753),
       (52,'315966107460266000','315966107559799000',630)]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})

def csvout(path,rows):
    if not rows: return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def load_classes(source):
    env={'torch':torch,'nn':nn,'F':F,'FastGeodis':FastGeodis}
    for file,names in [(source/'src/models/fastnsf.py',{'DT'}),
                       (source/'src/models/basic/nsfp_module.py',{'Neural_Prior','EarlyStopping'})]:
        tree=ast.parse(file.read_text())
        nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names]
        assert len(nodes)==len(names)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(file),'exec'),env)
    return env['DT'],env['Neural_Prior'],env['EarlyStopping']
def stats(d):
    return dict(mean_m=float(d.mean()),median_m=float(np.median(d)),p90_m=float(np.quantile(d,.9)),
                within_0_1=float((d<.1).mean()),within_0_2=float((d<.2).mean()),within_0_3=float((d<.3).mean()))
def savefig(fig,path):
    fig.savefig(path,dpi=180,bbox_inches='tight'); plt.close(fig)
def read_case(h5,vehicle,a,b,count):
    with h5py.File(h5,'r') as f:
        s,t=f[a],f[b]
        x=s['lidar'][:,:3].astype('float32'); q=t['lidar'][:,:3].astype('float32')
        eg=s['ego_motion'][:].astype('float32'); gt=s['flow'][:].astype('float32')
        sid=s['flow_instance_id'][:].ravel(); tid=t['flow_instance_id'][:].ravel()
        g0=s['ground_mask'][:].ravel().astype(bool); g1=t['ground_mask'][:].ravel().astype(bool)
        mask=s['eval_mask'][:].ravel().astype(bool)&s['flow_is_valid'][:].ravel().astype(bool)&~g0
    lo=np.array([-51.2,-51.2,-3]); hi=np.array([51.2,51.2,3])
    inside=~g0&np.isfinite(x).all(1)&((x>=lo)&(x<=hi)).all(1)
    target=~g1&np.isfinite(q).all(1)&((q>=lo)&(q<=hi)).all(1)
    # Match GPU float32 transform used by the model.
    xt=torch.as_tensor(x,device='cuda'); et=torch.as_tensor(eg,device='cuda')
    anchor=(xt@et[:3,:3].T+et[:3,3]).cpu().numpy()
    residual=gt-(anchor-x)
    mask &= np.isfinite(gt).all(1)&np.isfinite(x).all(1)&(np.linalg.norm(x[:,:2],axis=1)<=35)
    chosen=mask&(sid==vehicle)&(np.linalg.norm(residual,axis=1)>=.05)
    assert int(chosen.sum())==count,(vehicle,chosen.sum(),count)
    assert not (chosen&~inside).any()
    return dict(p=anchor[inside],q=q[target],flow=residual[inside],selected=chosen[inside],
                sid=sid[inside],tid=tid[target],vehicle=vehicle,a=a,b=b,
                source_indices=np.flatnonzero(inside),scored_indices=np.flatnonzero(chosen))
def make_dt(DT,p,q,gf=10):
    mn=torch.floor(torch.minimum(p.min(0).values,q.min(0).values)*gf-1)/gf
    mx=torch.ceil(torch.maximum(p.max(0).values,q.max(0).values)*gf+1)/gf
    dt=DT(q,mn,mx,gf,'cuda:0')
    return dt
def geometry(c,dt,out):
    v=c['vehicle']; folder=out/f'vehicle_{v}';folder.mkdir(exist_ok=True)
    m=c['selected']; p=c['p'][m]; flow=c['flow'][m]; q=c['q']; ids=c['tid']
    same=q[ids==v]; assert len(same)>0
    tree=cKDTree(q); same_tree=cKDTree(same)
    rows=[]; raw={'source_index':c['scored_indices']}
    for label,pts in [('zero',p),('gt',p+flow)]:
        d,idx=tree.query(pts); ds,_=same_tree.query(pts)
        raw[label+'_distance_full_m']=d;raw[label+'_distance_same_vehicle_m']=ds
        raw[label+'_nearest_id']=ids[idx]
        for name,dist in [('full',d),('same_vehicle_id',ds)]:
            rows.append(dict(vehicle=v,candidate=label,target=name,points=len(p),**stats(dist),
                             nearest_same_id_fraction=float((ids[idx]==v).mean()) if name=='full' else 1.))
    csvout(folder/'nearest_point_distances.csv',[dict(zip(raw,vals)) for vals in zip(*raw.values())])
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for a0,pts,title in [(ax[0],p,'Source after ego compensation'),(ax[1],p+flow,'Source moved by GT residual flow')]:
        a0.scatter(same[:,0],same[:,1],s=5,c='#e38b24',alpha=.5,label='Target: same instance ID')
        a0.scatter(pts[:,0],pts[:,1],s=5,c='#226eae',alpha=.6,label='Source vehicle')
        a0.set(xlabel='Target LiDAR x (m)',ylabel='Target LiDAR y (m)',title=title);a0.axis('equal');a0.legend(fontsize=8)
    both=np.concatenate([same,p,p+flow]);lo=both[:,:2].min(0)-.3;hi=both[:,:2].max(0)+.3
    for a0 in ax:a0.set_xlim(lo[0],hi[0]);a0.set_ylim(lo[1],hi[1])
    fig.suptitle(f'Experiment A | Vehicle {v} | REAL AV2 | {len(p)} scored points')
    savefig(fig,folder/'A_overlay.png')
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for a0,name in zip(ax,['full','same_vehicle_m']):
        key='distance_full_m' if name=='full' else 'distance_same_vehicle_m'
        for label,color in [('zero','#c24b35'),('gt','#168977')]:
            d=np.sort(raw[label+'_'+key]);a0.plot(d,np.arange(1,len(d)+1)/len(d),label=label,color=color)
        a0.set(xlabel='3D nearest-target distance (m)',ylabel='Fraction of source points',title='Full target' if name=='full' else 'Target: same instance ID',ylim=(0,1));a0.legend();a0.grid(alpha=.2)
    fig.suptitle(f'Experiment A | Vehicle {v}: zero flow vs GT flow')
    savefig(fig,folder/'A_distance_cdf.png')
    alphas=np.linspace(-.25,1.5,71); sweep=[]
    with torch.no_grad():
        for alpha in alphas:
            query=p+alpha*flow;d,_=tree.query(query);ds,_=same_tree.query(query)
            qt=torch.as_tensor(query,dtype=torch.float32,device='cuda'); val=dt.torch_bilinear_distance(qt)
            outside=((qt<torch.stack([dt.Vx[0],dt.Vy[0],dt.Vz[0]]))|(qt>torch.stack([dt.Vx[-1],dt.Vy[-1],dt.Vz[-1]]))).any(1)
            sweep.append(dict(vehicle=v,alpha=float(alpha),exact_full_mean_m=float(d.mean()),
                              exact_same_mean_m=float(ds.mean()),dt_full_mean_m=float(val.mean()),
                              epe_m=float(np.linalg.norm((alpha-1)*flow,axis=1).mean()),clipped_fraction=float(outside.float().mean())))
    csvout(folder/'loss_slice.csv',sweep)
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for key,label in [('exact_full_mean_m','Exact NN / full target'),('exact_same_mean_m','Exact NN / same vehicle'),('dt_full_mean_m','FastNSF DT / full target')]:
        ax[0].plot(alphas,[r[key] for r in sweep],label=label)
    ax[0].set(xlabel='Flow scale alpha (0 = still, 1 = GT)',ylabel='Mean distance / loss (m)',title='Geometric objective along GT direction');ax[0].legend(fontsize=8)
    ax[1].plot(alphas,[r['epe_m'] for r in sweep],color='#763f8a');ax[1].set(xlabel='Flow scale alpha',ylabel='3D EPE (m)',title='True motion error on the same path')
    for a0 in ax:a0.axvline(0,color='gray',ls=':');a0.axvline(1,color='gray',ls='--');a0.grid(alpha=.2)
    fig.suptitle(f'Experiment B | Vehicle {v} | GT used for offline probing only')
    savefig(fig,folder/'B_loss_slice.png')
    # Signed per-point improvement and NN correspondence proxy, not physical correspondence.
    info=dict(vehicle=v,points=len(p),source_input_points=len(c['p']),target_input_points=len(q),
              target_same_id_points=len(same),source_fraction=float(m.mean()),true_motion_mean_m=float(np.linalg.norm(flow,axis=1).mean()),
              zero_vs_gt_within_5cm_fraction=float((np.abs(raw['zero_distance_full_m']-raw['gt_distance_full_m'])<=.05).mean()),
              zero_not_worse_fraction=float((raw['zero_distance_full_m']<=raw['gt_distance_full_m']).mean()),
              mean_full_loss_reduction_zero_to_gt=float((raw['zero_distance_full_m']-raw['gt_distance_full_m']).sum()/len(c['p'])),
              gt_endpoint_same_id_fraction=float((raw['gt_nearest_id']==v).mean()))
    (folder/'geometry_summary.json').write_text(json.dumps(info,indent=2))
    return rows,info
def optimize(c,dt,Net,Early,out,seeds,iters):
    folder=out/f"vehicle_{c['vehicle']}"; summaries=[]
    p=torch.as_tensor(c['p'],device='cuda'); flow=torch.as_tensor(c['flow'],device='cuda');m=torch.as_tensor(c['selected'],device='cuda')
    torch.backends.cudnn.deterministic=True
    for seed in seeds:
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed)
        net=Net(filter_size=128,act_fn='relu',layer_size=8).cuda();net.init_weights();net.train()
        opt=torch.optim.Adam(net.parameters(),lr=.008,weight_decay=0)
        early={k:Early(patience=k,min_delta=5e-5) for k in [5,10,20,30,50,70]}
        stops={};best=float('inf');bestrow=None;bestflow=None;hist=[]
        torch.cuda.synchronize();start=time.perf_counter()
        for step in range(1,iters+1):
            opt.zero_grad(); pred=net(p);dist=dt.torch_bilinear_distance(p+pred);loss=dist.mean()
            with torch.no_grad():
                epe=torch.linalg.vector_norm(pred[m]-flow[m],dim=1).mean().item()
                projected=(pred[m]*flow[m]).sum().item()/float((flow[m]**2).sum())
                row=dict(vehicle=c['vehicle'],seed=seed,step=step,full_loss_m=loss.item(),
                         vehicle_loss_m=dist[m].mean().item(),vehicle_epe_m=epe,
                         vehicle_pred_motion_m=torch.linalg.vector_norm(pred[m],dim=1).mean().item(),
                         gt_direction_progress=projected)
                hist.append(row)
                if row['full_loss_m']<=best:
                    best=row['full_loss_m'];bestrow=row.copy();bestflow=pred[m].detach().cpu().numpy().copy()
                for patience,e in early.items():
                    if patience not in stops and e.step(loss.detach()):
                        stops[patience]=dict(vehicle=c['vehicle'],seed=seed,patience=patience,
                                             stop_step=step,export_step=bestrow['step'],vehicle_epe_m=bestrow['vehicle_epe_m'],full_loss_m=best)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite optimization loss')
            loss.backward();opt.step()
            if step%200==0:print('TRACE',c['vehicle'],seed,step,row['full_loss_m'],epe,flush=True)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        csvout(folder/f'trajectory_seed_{seed}.csv',hist)
        csvout(folder/f'earlystop_seed_{seed}.csv',list(stops.values()))
        np.savez_compressed(folder/f'best_prediction_seed_{seed}.npz',source_indices=c['scored_indices'],pred_residual_flow=bestflow,gt_residual_flow=c['flow'][c['selected']])
        summaries.append(dict(vehicle=c['vehicle'],seed=seed,iterations=iters,export_step=bestrow['step'],
                              best_loss_m=best,export_epe_m=bestrow['vehicle_epe_m'],last_epe_m=hist[-1]['vehicle_epe_m'],
                              minimum_observed_epe_m=min(r['vehicle_epe_m'] for r in hist),instrumented_runtime_s=elapsed))
        print('DONE',summaries[-1],flush=True)
        del net,opt,pred,dist,loss;gc.collect();torch.cuda.empty_cache()
    fig,ax=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for seed in seeds:
        with open(folder/f'trajectory_seed_{seed}.csv') as f:hist=list(csv.DictReader(f))
        x=[int(r['step']) for r in hist]
        for a0,key in zip(ax,['full_loss_m','vehicle_epe_m','gt_direction_progress']):a0.plot(x,[float(r[key]) for r in hist],label=f'seed {seed}',lw=1)
    for a0,title,ylabel in zip(ax,['Actual optimization objective','Vehicle motion error','Progress along true motion'],['Full scene DT loss (m)','Vehicle 3D EPE (m)','Projection (1 = GT)']):
        a0.set(xlabel='Forward step',ylabel=ylabel,title=title);a0.grid(alpha=.2);a0.legend(fontsize=8)
    fig.suptitle(f'Experiment C | Vehicle {c["vehicle"]} | no early stopping | same frozen DT for all seeds')
    savefig(fig,folder/'C_optimization.png')
    return summaries
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--iters',type=int,default=1000);ap.add_argument('--seeds',default='42069,42070,42071');args=ap.parse_args()
    root=args.root;out=root/'results';out.mkdir(exist_ok=True)
    src=root/f'OpenSceneFlow-{REV}';h5=root/'data/source'/f'{SCENE}.h5'
    expected='5491a6c2d7f6890ec50962c60d3cae4bded1a0c8b7505329ab61b8a92e39c947'
    assert sha(h5)==expected,'H5 SHA256 differs from team archive'
    DT,Net,Early=load_classes(src);torch.set_num_threads(8)
    provenance=dict(scene=SCENE,data_sha256=expected,opensceneflow_commit=REV,torch=torch.__version__,
                    numpy=np.__version__,gpu=torch.cuda.get_device_name(),seeds=args.seeds,iters=args.iters,
                    lr=.008,grid_factor=10,min_delta=5e-5,early_stopping=False,
                    note='Fresh initializations, not original archived snapshots. Fixed DT across seeds per pair; runtime includes diagnostic instrumentation.',
                    source_hashes={str(p.relative_to(src)):sha(p) for p in [src/'src/models/fastnsf.py',src/'src/models/basic/nsfp_module.py']})
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2));allrows=[];infos=[];runs=[]
    for vehicle,a,b,n in CASES:
        c=read_case(h5,vehicle,a,b,n);print('CASE',vehicle,'source',len(c['p']),'target',len(c['q']),flush=True)
        p=torch.as_tensor(c['p'],device='cuda');q=torch.as_tensor(c['q'],device='cuda')
        dt=make_dt(DT,p,q);folder=out/f'vehicle_{vehicle}';folder.mkdir(exist_ok=True)
        torch.save({'D':dt.D.cpu(),'axes':[dt.Vx.cpu(),dt.Vy.cpu(),dt.Vz.cpu()]},folder/'distance_map.pt')
        rows,info=geometry(c,dt,out);allrows+=rows;infos.append(info)
        runs+=optimize(c,dt,Net,Early,out,[int(x) for x in args.seeds.split(',')],args.iters)
        del dt,p,q;gc.collect();torch.cuda.empty_cache()
    csvout(out/'A_distance_summary.csv',allrows);csvout(out/'C_run_summary.csv',runs)
    (out/'A_geometry_summary.json').write_text(json.dumps(infos,indent=2))
    (out/'SUCCESS.txt').write_text('All requested real-data diagnostics completed.\n')
    print('ALL COMPLETE',flush=True)
if __name__=='__main__':main()

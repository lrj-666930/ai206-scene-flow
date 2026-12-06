"""Replot saved evidence; does not rerun optimization."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_overlap_study import CASES,SCENE,read_case,savefig
root=Path('/root/autodl-tmp/fastnsf_overlap_study');out=root/'results'
def read(p):return list(csv.DictReader(p.open()))
fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
for row,(v,a,b,n) in zip(axes,CASES):
    c=read_case(root/'data/source'/f'{SCENE}.h5',v,a,b,n);p=c['p'][c['selected']];gt=c['flow'][c['selected']];same=c['q'][c['tid']==v];folder=out/f'vehicle_{v}'
    both=np.concatenate([same,p,p+gt]);lo=both[:,:2].min(0)-.3;hi=both[:,:2].max(0)+.3
    f,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for axis,query,title in [(ax[0],p,'Original source (ego compensated)'),(ax[1],p+gt,'Source moved by GT residual flow')]:
        axis.scatter(same[:,0],same[:,1],s=5,c='#e38b24',alpha=.5,label='Target same instance ID');axis.scatter(query[:,0],query[:,1],s=5,c='#226eae',alpha=.6,label='Source vehicle')
        axis.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel='Target LiDAR x (m)',ylabel='Target LiDAR y (m)',title=title);axis.set_aspect('equal');axis.legend(fontsize=8)
    f.suptitle(f'Experiment A | Vehicle {v} | REAL AV2 | identical axes in both panels');savefig(f,folder/'A_overlay.png')
    f,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained');tree=cKDTree(c['q']);indices=np.linspace(0,len(p)-1,24).astype(int)
    for axis,query,title in [(ax[0],p,'Zero-flow nearest targets'),(ax[1],p+gt,'GT-flow nearest targets')]:
        d,idx=tree.query(query);axis.scatter(same[:,0],same[:,1],s=4,c='#e38b24',alpha=.35)
        for i in indices:
            endpoint=c['q'][idx[i]];axis.plot([query[i,0],endpoint[0]],[query[i,1],endpoint[1]],c='#555555',lw=.7)
        axis.scatter(query[indices,0],query[indices,1],s=12,c='#226eae');axis.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel='Target LiDAR x (m)',ylabel='Target LiDAR y (m)',title=title);axis.set_aspect('equal')
    f.suptitle(f'Experiment A | Vehicle {v} | 24 deterministic NN examples | XY projection of 3D NN');savefig(f,folder/'A_nearest_neighbors.png')
    distances=read(out/'A_distance_summary.csv');r0=next(r for r in distances if int(r['vehicle'])==v and r['candidate']=='zero' and r['target']=='full');r1=next(r for r in distances if int(r['vehicle'])==v and r['candidate']=='gt' and r['target']=='full')
    row[0].bar(['Zero flow','GT flow'],[float(r0['mean_m']),float(r1['mean_m'])],color=['#c24b35','#168977']);row[0].set(title=f'Vehicle {v}: nearest-point distance',ylabel='Mean 3D distance (m)')
    slices=read(folder/'loss_slice.csv')
    for key,label in [('exact_full_mean_m','Exact nearest point'),('dt_full_mean_m','FastNSF DT')]:row[1].plot([float(r['alpha']) for r in slices],[float(r[key]) for r in slices],label=label)
    row[1].axvline(0,ls=':',c='gray');row[1].axvline(1,ls='--',c='gray');row[1].set(title=f'Vehicle {v}: loss landscape slice',xlabel='Flow scale (0 = still, 1 = GT)',ylabel='Mean distance / loss (m)');row[1].legend(fontsize=8)
    f,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for seed in [42069,42070,42071]:
        hist=read(folder/f'trajectory_seed_{seed}.csv');x=np.array([int(r['step']) for r in hist]);ys=np.array([float(r['vehicle_epe_m']) for r in hist]);line,=row[2].plot(x,ys,label=str(seed),lw=1)
        line2,=ax[0].plot(x,ys,label=str(seed),lw=1)
        ax[1].plot(x,[float(r['full_loss_m']) for r in hist],label=str(seed),lw=1)
        for stop in read(folder/f'earlystop_seed_{seed}.csv'):
            if int(stop['patience'])==10:
                st=int(stop['stop_step']);ax[0].scatter([st],[ys[st-1]],color=line2.get_color(),marker='X',s=65,zorder=5)
    row[2].set(title=f'Vehicle {v}: actual optimization',xlabel='Forward step',ylabel='Vehicle EPE (m)',xlim=(0,300));row[2].legend(fontsize=8)
    ax[0].set(title='Initial 300 steps; X = patience-10 stop',xlabel='Forward step',ylabel='Vehicle EPE (m)',xlim=(0,300))
    ax[1].set(title='Full-scene objective (log scale)',xlabel='Forward step',ylabel='DT loss (m)',yscale='log')
    for axis in ax:axis.legend(fontsize=8);axis.grid(alpha=.2)
    f.suptitle(f'Experiment C | Vehicle {v} | early stopping replayed on recorded trajectories');savefig(f,folder/'C_earlystop_zoom.png')
for row in axes:
    for ax in row:ax.grid(axis='y',alpha=.2)
fig.suptitle('FastNSF overlap study | Real AV2 cases | 3D metrics, ego-compensated motion')
savefig(fig,out/'overview.png')
maps={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('vehicle_*/distance_map.pt')}
(out/'distance_map_sha256.json').write_text(json.dumps(maps,indent=2))
print('REFINED_FIGURES_AND_MAP_HASHES_READY')

"""Controlled geometry experiment: translate a real observed vehicle point set.
This is constructed paired data, not the original second scan or a FastNSF run.
"""
from pathlib import Path
import argparse
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_overlap_study import CASES,SCENE,read_case,csvout,savefig
ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);args=ap.parse_args();root=args.root;out=root/'results'
rows=[];curves=[]
for vehicle,a,b,n in CASES:
    c=read_case(root/'data/source'/f'{SCENE}.h5',vehicle,a,b,n)
    p=c['p'][c['selected']].astype('float64');f=c['flow'][c['selected']]
    direction=f.mean(0);direction[2]=0;direction/=np.linalg.norm(direction)
    perpendicular=np.array([-direction[1],direction[0],0.])
    for name,axis in [('GT horizontal direction',direction),('Perpendicular horizontal',perpendicular)]:
        for length in [.25,.5,1.,2.,3.,5.]:
            shift=axis*length;q=p+shift;tree=cKDTree(q)
            d,idx=tree.query(p);gt,_=tree.query(p+shift)
            rows.append(dict(vehicle=vehicle,direction=name,translation_m=length,zero_epe_m=length,
                             zero_nn_mean_m=float(d.mean()),zero_nn_median_m=float(np.median(d)),
                             zero_nn_under_0_2_fraction=float((d<.2).mean()),
                             zero_wrong_physical_correspondence_fraction=float((idx!=np.arange(len(p))).mean()),
                             gt_nn_mean_m=float(gt.mean())))
            for alpha in np.linspace(0,1,51):
                ds,_=tree.query(p+alpha*shift)
                curves.append(dict(vehicle=vehicle,direction=name,translation_m=length,alpha=float(alpha),mean_nn_m=float(ds.mean())))
csvout(out/'D_controlled_geometry.csv',rows);csvout(out/'D_controlled_loss_slices.csv',curves)
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for row,vehicle in zip(axes,[81,52]):
    for name in ['GT horizontal direction','Perpendicular horizontal']:
        values=[r for r in rows if r['vehicle']==vehicle and r['direction']==name]
        x=[r['translation_m'] for r in values]
        row[0].plot(x,[r['zero_nn_mean_m'] for r in values],'o-',label=name)
        row[1].plot(x,[r['zero_wrong_physical_correspondence_fraction'] for r in values],'o-',label=name)
    row[0].plot([.25,5],[.25,5],'k--',lw=1,label='Zero-flow EPE = true translation')
    row[0].set(title=f'Vehicle {vehicle}: NN distance vs true displacement',xlabel='Known translation (m)',ylabel='Mean original-location NN distance (m)')
    row[1].set(title=f'Vehicle {vehicle}: wrong physical match',xlabel='Known translation (m)',ylabel='Wrong-index fraction',ylim=(0,1.03))
    for ax in row:ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.suptitle('Experiment D | CONSTRUCTED pairs from real vehicle shapes | no sampling change, no background')
savefig(fig,out/'D_controlled_geometry.png')
print('CONTROLLED_EXPERIMENT_COMPLETE',flush=True)

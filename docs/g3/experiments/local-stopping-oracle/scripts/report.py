"""CPU-only summaries and figures. Run in the experiment directory."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
T=Path('tables')
F=Path('figures'); F.mkdir(exist_ok=True)
def load(n):return pd.read_csv(T/(n+'.csv'))
def save(n,d):d.to_csv(T/(n+'.csv'),index=False,na_rep='NA')
def figout(f,n):
    for ext in ('png','pdf'):f.savefig(F/(n+'.'+ext),dpi=190,bbox_inches='tight')
    plt.close(f)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlelocation':'left'})
blue='#22577a';teal='#008678';orange='#d45e28';grey='#697687';purple='#754c91'
palette=[grey,blue,'#49a5ae',teal,purple]
groups=load('groups').set_index('split').loc[['main','heldout','development']]
runs=load('runs')
assert len(runs)==1080
s=load('scenes')
dev=s[s.split=='development'].sort_values('local_pct').reset_index(drop=True)
assert len(dev)==20
q=runs[(runs.variant=='best20')&(runs.split=='development')]
obj=load('objects')
o=obj[(obj.split=='development')&(obj.instance>0)].copy()
rng=np.random.default_rng(20261220)
ix=rng.integers(0,20,(10000,20))
stats=[]
for col in [g+'_'+unit for g in ['global','dynamic_static','object','local','point'] for unit in ['m','mm','pct']]:
    a=dev[col].to_numpy()
    lo,hi=np.quantile(a[ix].mean(1),[.025,.975])
    stats.append(dict(metric=col,mean=a.mean(),median=np.median(a),sd=a.std(ddof=1),minimum=a.min(),maximum=a.max(),low=lo,high=hi))
save('bootstrap',pd.DataFrame(stats))
save('thresholds',pd.DataFrame([dict(metric=k,threshold=t,above=int((dev[k]>t).sum()),n=20,fraction=(dev[k]>t).mean()) for k,ts in [('local_pct',[2,5,10,20]),('local_mm',[1,5,10])] for t in ts]))
fields=['fraction','objects','motion','abs_gap','dt_mean','maximum','n','overlap5']
save('correlations',pd.DataFrame([dict(feature=k,pearson=dev[k].corr(dev.local_pct),spearman=dev[k].rank().corr(dev.local_pct.rank()),n=dev[k].count()) for k in fields]))
def describe(data,cols):
    return data[cols].describe().T.rename_axis('metric').reset_index()
save('times',describe(q,['t_dyn','t_static','gap','abs_gap','sd','span','overlap1','overlap5','iou1','iou5','distinct','t_B','stop','export']))
o['movement']=pd.cut(o.motion,[0,.1,.3,.6,1,2,np.inf],include_lowest=True)
o['velocity']=pd.cut(o.speed,[0,1,3,6,10,20,np.inf],include_lowest=True)
o['density']=pd.cut(o.points,[0,10,50,200,500,1000,np.inf])
bins=[]
for field in ['movement','velocity','density','category']:
    for name,g in o.groupby(field,observed=True):
        bins.append(dict(field=field,bin=str(name),n=len(g),scenes=g.scene.nunique(),mean=g.t.mean(),median=g.t.median(),q25=g.t.quantile(.25),q75=g.t.quantile(.75),gain_mm=g.gain.mean()*1000,extra_mm=g.extra.mean()*1000))
save('bins',pd.DataFrame(bins))
dense=runs[(runs.variant!='instant20')&runs.key.isin(runs[runs.variant=='best10'].key)]
cols=list('ABCDE')+['local_pct','local_mm','distinct']
save('sensitivity',dense.groupby(['split','variant'])[cols].mean().reset_index())
save('instant',load('supplement').query("variant in ['best20','instant20']").groupby(['split','variant'])[cols].mean().reset_index())
fig,ax=plt.subplots(figsize=(9,4.4),layout='constrained')
for i,k in enumerate('ABCDE'):
    bars=ax.bar(np.arange(3)+(i-2)*.165,groups[k]*1000,.15,color=palette[i],label=['A  G3','B  Frame','C  Motion split','D  Instance','E  Point'][i])
    ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=8)
ax.set_xticks(range(3),['Main · 31 pairs','Regression · 15 pairs','Development · 200 pairs'])
ax.set(ylabel='Overall EPE (mm)',ylim=(0,groups.A.max()*1200))
ax.legend(ncol=5,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
figout(fig,'01-methods')
fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
v=dev.local_pct
bars=ax.bar(np.arange(20),v,color=[teal if x>5 else grey for x in v])
ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=3)
for t,col in [(5,orange),(10,blue)]:ax.axhline(t,color=col,ls='--',lw=1,label=f'{t}%')
ax.set_xticks(range(20),dev.scene.str[:8],rotation=50,ha='right')
ax.set(ylabel='Reduction vs frame oracle (%)',title='Development scenes  /  B → D',ylim=(0,max(12,v.max()*1.14)))
ax.legend(frameon=False)
figout(fig,'02-local')
fig,ax=plt.subplots(figsize=(5.6,5.3),layout='constrained')
ax.plot([0,500],[0,500],ls='--',c=grey)
ax.scatter(q.t_static,q.t_dyn,color=teal,s=19,alpha=.3)
ax.set(xlabel='Static optimum (steps)',ylabel='Dynamic optimum (steps)',title='Development  /  nonempty regions',xlim=(0,510),ylim=(0,510),aspect='equal')
figout(fig,'03-motion')
cur=load('curves')
cars=['25e5c600_315966107460266000','25e5c600_315966113460081000']
fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
for ax,key,car in zip(axs,cars,[52,81]):
    frame=cur[(cur.key==key)&(cur.seed==42069)]
    other=obj[(obj.key==key)&(obj.seed==42069)&(obj.instance!=car)&(obj.instance>0)].nlargest(2,'points')
    for k,col in zip(['all','dyn','static',str(car),*other.instance.astype(str)],[blue,orange,teal,purple,grey,'#be9146']):
        g=frame[frame.region==k].sort_values('t')
        ax.plot(g.t,g.epe,color=col,label=k if not k.isdigit() else 'ID '+k)
        best=g.loc[g.epe.idxmin()]
        ax.scatter(best.t,best.epe,color=col,s=33,zorder=5)
    ax.axvline(runs[(runs.key==key)&(runs.seed==42069)].stop.iloc[0],ls='--',color='#222222',label='G3 stop')
    ax.set(xlabel='Budget (steps)',ylabel='3D EPE (m, log scale)',yscale='log',title=f'Vehicle {car}  /  seed 42069')
    ax.legend(frameon=False,ncol=2,fontsize=8)
figout(fig,'04-curves')
fig,axs=plt.subplots(1,2,figsize=(11,5),layout='constrained',sharey=True)
for ax,k,title in zip(axs,['category','movement'],['Object type (8 most frequent)','GT displacement (m)']):
    data=o if k!='category' else o[o.category.isin(o.category.value_counts().head(8).index)]
    v=[(str(u),g.t) for u,g in data.groupby(k,observed=True)]
    b=ax.boxplot([a for _,a in v],patch_artist=True,showfliers=False,medianprops=dict(color='white',lw=2))
    for patch in b['boxes']:patch.set_facecolor(blue if k=='category' else teal)
    ax.set_xticks(np.arange(1,len(v)+1),[u for u,_ in v],rotation=43,ha='right',fontsize=8)
    ax.set(title=title,ylim=(0,510))
axs[0].set_ylabel('Object optimum (steps)')
figout(fig,'05-objects')
fig,axs=plt.subplots(2,2,figsize=(9,6.4),sharey=True,layout='constrained')
for ax,k,label in zip(axs.flat,fields,['Dynamic fraction','Dynamic instances per pair','Mean GT displacement (m)','Mean absolute step gap']):
    ax.scatter(dev[k],dev.local_pct,c=teal,s=38)
    ax.axhline(5,ls='--',lw=.8,color=orange)
    ax.set(xlabel=label,ylabel='B → D reduction (%)')
figout(fig,'06-features')
v=load('vectors')
cases=[('Car 52',cars[0],52),('Car 81',cars[1],81)]
for pos,label in [(0,'Low'),(9,'Median'),(19,'High')]:
    g=q[(q.scene==dev.iloc[pos].scene)&(q.seed==42069)]
    choices=g[g.objects>0]
    if not len(choices):choices=g
    key=choices.loc[(choices.local_pct-g.local_pct.median()).abs().idxmin(),'key']
    cases.append((label,key,None))
rows=[]
fig,axs=plt.subplots(5,4,figsize=(12,11),layout='constrained',sharex=True,sharey=True)
for i,(name,key,car) in enumerate(cases):
    g=v[(v.key==key)&(v.seed==42069)&(v.instance>0)]
    ids=list(g[g.t==20].instance)
    ids=sorted(ids,key=lambda j:(j!=car,-int(obj[(obj.key==key)&(obj.instance==j)&(obj.seed==42069)].points.iloc[0])))[:3]
    for j,t in enumerate([20,100,300,500]):
        ax=axs[i,j]
        if i==0:ax.set_title(str(t)+' steps')
        if j==0:ax.set_ylabel(name+' · '+key[:8])
        ax.set_aspect('equal')
        for l,item in enumerate(ids):
            z=g[(g.t==t)&(g.instance==item)].iloc[0]
            rows.append(dict(case=name,**z.to_dict()))
            y=3-3*l
            ax.text(-3.9,y,'#'+str(item),va='center',fontsize=8)
            for dx,dy,col in [(z.gx,z.gy,grey),(z.px,z.py,orange)]:
                ax.quiver(0,y,dx,dy,angles='xy',scale_units='xy',scale=1,color=col,width=.012,alpha=.85)
            ax.scatter(0,y,s=8,c=blue)
        if not ids:ax.text(0,0,'No dynamic instances',ha='center',fontsize=8)
        ax.set(xlim=(-4,4),ylim=(-5.5,5.5),xticks=[-3,0,3],yticks=[])
save('cases',pd.DataFrame(rows))
fig.suptitle('Mean XY displacement (m)  /  grey: GT · orange: prediction · vertically offset origins')
figout(fig,'07-cases')

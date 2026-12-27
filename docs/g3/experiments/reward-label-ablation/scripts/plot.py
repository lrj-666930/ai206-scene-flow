from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
T=Path('tables')
F=Path('figures')
F.mkdir(exist_ok=True)
colors=['#006d77','#bd501c']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(fig,n):
    fig.tight_layout()
    for fmt in ['pdf','png']:fig.savefig(F/(n+'.'+fmt),dpi=190,bbox_inches='tight')
    plt.close(fig)
def diagnosis():
    data=pd.read_csv(T/'states.csv')
    data=data[data.h==160]
    fig,ax=plt.subplots(figsize=(7,5))
    for k,col in zip(['original','extra','val'],colors+['#6854af']):
        v=data[data.group==k]
        ax.scatter(v.dyn,v.tw,s=10,color=col,label=k,alpha=.45)
    ax.axhline(0,color='grey',lw=.7)
    ax.axvline(.05,color='grey',ls='--')
    ax.legend()
    ax.set(xlabel='Dynamic EPE gain (m)',ylabel='Three-way gain (m)',title='160-step horizon | training and original validation states')
    save(fig,'01-gain')
    fig,axes=plt.subplots(2,3,figsize=(11,6),sharex=True,sharey=True)
    for i,ax in enumerate(axes.flat):
        for k,v,col in zip(['Original','D1'],[data[data.group=='original'],data[data.group!='val']],colors):
            x=np.sort(v[f'R{i}'])
            ax.step(x,np.arange(1,len(x)+1)/len(x),color=col,label=k)
        ax.set(title=f'R{i}',xlabel='Gain (m)',ylabel='Cumulative fraction',xscale='symlog')
        ax.set_xscale('symlog',linthresh=.02)
    axes[0,0].legend()
    save(fig,'02-distribution')

def plots():
    s=pd.read_csv(T/'summary.csv')
    s=s[(s.split=='fresh')&(s['mode']=='C')].set_index('model')
    def compare(keys,n,penalty=False):
        fig,axes=plt.subplots(1,len(keys),figsize=(max(6,4.4*len(keys)),4.1),squeeze=False)
        for ax,(k,title) in zip(axes.flat,keys):
            for size,col in zip(['Original','D1'],colors):
                ix=[2,3,4,5] if penalty else range(6)
                x=[0,.5,1,2] if penalty else [f'R{i}' for i in ix]
                v=s.loc[[f'{size}-R{i}' for i in ix]]
                ax.errorbar(x,v[k+'_mean'],yerr=v[k+'_std'],color=col,marker='o',capsize=4,label=size)
                ax.set(ylabel=title,xlabel='Penalty weight' if penalty else 'Reward label')
            limits={'tw':(.077,.100),'fd':(.125,.222),'overall':(.045,.061),'fs':(.041,.055),'bs':(.041,.055)}
            if k in limits:ax.set_ylim(*limits[k])
            ax.legend()
        fig.suptitle('Fresh scenes | C: validation budget matched | mean ± SD')
        save(fig,n)
    compare([('tw','Three-way EPE (m)')],'03-three')
    compare([(k,k.upper()+' (m)') for k in ['fd','fs','bs']],'04-classes')
    compare([('overall','Overall EPE (m)')],'05-overall')
    compare([('trigger','Continuation fraction'),('steps','Forward steps')],'06-budget')
    compare([(k,k+' (m)') for k in ['tw','fd','fs','bs','overall']],'08-penalty',True)
    fig,ax=plt.subplots(figsize=(10,6))
    for size,col in zip(['Original','D1'],colors):
        for i in range(6):
            r=s.loc[f'{size}-R{i}']
            ax.errorbar(r.mean_s_mean,r.tw_mean,xerr=r.mean_s_std,yerr=r.tw_std,color=col,ecolor=col+'55',fmt='o',label=size if not i else None)
            shift=[(12,22),(-40,-24),(-40,12),(-32,-21),(12,-15),(13,-32)] if size=='Original' else [(-4,34),(20,-16),(5,-28),(-47,-8),(-45,12),(-42,29)]
            ax.annotate(f'R{i}',(r.mean_s_mean,r.tw_mean),xytext=shift[i],textcoords='offset points',color=col,arrowprops=dict(arrowstyle='-',color=col))
    ax.set_ylim(.077,.100)
    ax.set(xlabel='Online time (s)',ylabel='Three-way EPE (m)',title='Fresh scenes | C | mean ± SD')
    ax.legend()
    save(fig,'07-cost')
    raw=pd.read_csv(T/'scores.csv')
    raw=raw[(raw.split=='fresh')&(raw['mode']=='C')]
    fig,ax=plt.subplots(figsize=(7,4))
    for size,col in zip(['Original','D1'],colors):
        v=raw[raw.model.str.startswith(size+'-')].copy()
        v['seed']=v.name.str[-5:]
        m=v.pivot(index='seed',columns='model',values='tw')
        delta=m.sub(m.iloc[:,0],axis=0)
        ax.errorbar([f'R{i}' for i in range(6)],delta.mean(),yerr=delta.std(),label=size,color=col,marker='o',capsize=4)
    ax.legend()
    ax.set(ylabel='Three-way minus R0 (m)',title='Fresh scenes | C | paired MLP seeds')
    save(fig,'09-size')
    v=pd.read_csv(T/'scenes.csv')
    v=v[(v.split=='fresh')&(v['mode']=='C')]
    fig,axes=plt.subplots(1,2,figsize=(10,5))
    mats=[]
    for size in ['Original','D1']:
        m=v[v.model.str.startswith(size+'-')].pivot_table(index='scene',columns='model',values='tw')
        mats.append(m.sub(m.iloc[:,0],axis=0))
    lim=max(np.abs(m.values).max() for m in mats) or .001
    for ax,m,size in zip(axes,mats,['Original','D1']):
        im=ax.imshow(m.values,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
        ax.set_xticks(range(6),[f'R{i}' for i in range(6)])
        ax.set_yticks(range(len(m)),m.index.str[:8])
        ax.set_title(size)
        fig.colorbar(im,ax=ax)
    fig.suptitle('Fresh scenes | C | Three-way minus R0 (m)')
    save(fig,'10-scenes')
if __name__=='__main__':
    diagnosis()
    if (T/'summary.csv').exists():
        runs=pd.read_csv(T/'online.csv')
        if runs.groupby('split').key.nunique().to_dict()=={'fresh':50,'regression':15}:
            plots()
        else:
            print('Incomplete test coverage: skip comparative figures')

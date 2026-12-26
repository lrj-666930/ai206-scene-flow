from pathlib import Path
import csv,statistics as st
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
p=Path(__file__).parent/'results'
def read(name):
 with (p/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
rows=read('summary.csv')
ref,= [x for x in rows if x['model']=='G3']
d=[x for x in rows if x['model'].startswith('D1-')]
assert len(d)==3 and all(int(x['timed'])==60 and int(x['pairs'])==30 for x in rows)
keys=['EPE_m','FD_m','FS_m','BS_m','three_way_m','dynamic_BNEPE','mean_s','p95_s','steps']
def calc(items,baseline,k,scene):
 a=float(baseline[k]);b=[float(r[k]) for r in items]
 return dict(scene=scene,metric=k,G3=a,D1_mean=st.mean(b),D1_sd=st.stdev(b),delta=st.mean(b)-a)
table=[calc(d,ref,k,'all') for k in keys]
sr=read('scenes.csv')
for scene in sorted(set(x['scene'] for x in sr)):
 t=[x for x in sr if x['scene']==scene]
 table.extend(calc([x for x in t if x['model']!='G3'],next(x for x in t if x['model']=='G3'),k,scene) for k in keys)
with (p/'comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
fig,axs=plt.subplots(2,4,figsize=(13,6.4))
colors=['#475569','#047d78']
for ax,r,label in zip(axs.flat,table,['Overall EPE (m)','Dynamic foreground (m)','Static foreground (m)','Static background (m)','Three-way EPE (m)','Dynamic BNEPE','Mean time (s)','P95 time (s)']):
 a,b,e=r['G3'],r['D1_mean'],r['D1_sd']
 ax.bar([0,1],[a,b],color=colors,width=.59,zorder=2)
 ax.errorbar([1],[b],yerr=[e],capsize=4,color='#102132',fmt='none',zorder=3)
 ax.set_ylim(0,max(a,b+e)*1.33)
 for i,v in enumerate([a,b]):ax.text(i,v+i*e+ax.get_ylim()[1]*.035,f'{v:.4f}',ha='center',weight='bold')
 ax.set_xticks([0,1],['Original G3','D1']);ax.set_title(label,fontsize=11)
 ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='y',alpha=.18)
fig.suptitle('G3   /   AV2 held-out evaluation     •     3 scenes, 15 pairs',weight='bold',fontsize=16)
fig.text(.5,.018,'Lower is better   |   D1: mean ± sample SD across 3 MLP seeds   |   2 FastNSF initializations per pair   |   RTX 4090 D',ha='center')
fig.tight_layout(rect=(0,.05,1,.95))
for ext in ('png','pdf'):fig.savefig(p/('comparison.'+ext),dpi=200)

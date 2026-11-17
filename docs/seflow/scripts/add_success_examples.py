from pathlib import Path
import csv,json,zipfile,os,math
import numpy as np
from PIL import Image,ImageDraw,ImageFont
O=Path('outputs/seflow_evidence')
rows=list(csv.DictReader((O/'per_frame_metrics.csv').open()))
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',19)
cases=[]
for no,i in enumerate([24,11],1):
 r=rows[i]; d=dict(np.load(O/'predictions'/('%02d.npz'%i))); p=d['pc'][:,:2]; valid=d['metric_mask'].astype(bool); dyn=valid & d['dynamic'].astype(bool)
 cells,num=np.unique(np.floor(p[dyn]/3.5).astype(int),axis=0,return_counts=True); center=(cells[num.argmax()]+.5)*3.5
 c=dict(r,zoom_center_xy_m=center.tolist(),selection='Two lowest frame dynamic EPEs; zoom centered on most populated 3.5 m dynamic grid cell.')
 for zoom in [False,True]:
  lo=center-3.5 if zoom else np.array([-35,-35]); span=7 if zoom else 70
  m=valid & ((p>=lo)&(p<=lo+span)).all(1); ids=np.flatnonzero(m); rng=np.random.default_rng(42)
  if zoom:c['zoom_dynamic_epe_m']=float(d['error'][m&dyn].mean())
  im=Image.new('RGB',(1500,585),'white'); g=ImageDraw.Draw(im); g.text((20,8),'AV2 sample %02d   |   %s -> %s   |   frame dynamic EPE %.2f cm'%(i,r['timestamp0'],r['timestamp1'],float(r['dynamic_epe'])*100),font=font,fill='black')
  q=rng.choice(np.flatnonzero(m&dyn),min(85,(m&dyn).sum()),replace=False)
  for j,name in enumerate(['Ground truth residual flow','SeFlow residual flow','Point endpoint error']):
   x=15+498*j; g.text((x,44),name,font=font,fill='black'); panel=Image.new('RGB',(470,470),'#202536'); h=ImageDraw.Draw(panel)
   xy=(p-lo)/span*469; xy[:,1]=469-xy[:,1]
   for k in ids:
    a,b=map(int,xy[k]); e=min(1,float(d['error'][k])/.5); col=(int(55+200*e),int(70+120*e),int(110-80*e)) if j==2 else ('#59dbe0' if dyn[k] else '#9399a6'); h.point((a,b),fill=col)
   if j<2:
    f=d[['gt','pred'][j]]-d['rigid']
    for k in q:
     a,b=xy[k]; dx,dy=f[k,:2]*469/span; h.line((a,b,a+dx,b-dy),fill='white',width=2); h.ellipse((a+dx-1,b-dy-1,a+dx+1,b-dy+1),fill='white')
   im.paste(panel,(x,74))
  g.text((15,551),'BEV %.0f x %.0f m   |   white vectors: ego motion removed, 1x   |   cyan: moving points   |   error: blue 0 m to yellow 0.5 m and above'%(span,span),font=font,fill='black')
  key='zoom' if zoom else 'overview'; fn='success_%d_%s_sample_%02d.png'%(no,key,i); im.save(O/'figures'/fn);c[key]=fn
 cases.append(c)
(O/'success_cases.json').write_text(json.dumps(cases,indent=2),encoding='utf8')
for name,section in [('复现说明.md','\n\n## 低误差示例\n\n索引 24、11 是这 31 对帧中动态点平均误差最低的两例，分别为 6.76 cm、8.00 cm。新增 4 张图位于 figures/success_*，每例含总览与局部图，数值见 success_cases.json。局部图以动态点最多的 3.5 m 网格为中心。全包现有 9 张图。\n'),('REPORT.md','\n\nFour low-error example figures for samples 24 and 11 are included under figures/success_*. See success_cases.json for the numerical data. Nine figures total.\n')]:
 path=O/name;path.write_text(path.read_text(encoding='utf8')+section,encoding='utf8')
zpath=O.parent/'seflow_evidence_full.zip';tmp=zpath.with_suffix('.tmp')
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
 for f in O.rglob('*'):
  if f.is_file():z.write(f,f.relative_to(O))
with zipfile.ZipFile(tmp) as z:
 assert z.testzip() is None and sum(n.endswith('.npz') for n in z.namelist())==31 and sum(n.endswith('.png') for n in z.namelist())==9 and 'success_cases.json' in z.namelist()
os.replace(tmp,zpath);print(zpath.stat().st_size)

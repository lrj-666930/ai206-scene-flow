"""Offline audit of 520 measured runs. No packages or GPU required."""
import csv,statistics as st,math,hashlib
from pathlib import Path

P=Path(__file__).resolve().parent
R=P/'reference'
def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def check(ok,msg):
 if not ok:raise ValueError(msg)
def analyze(group,count,dynamic_count):
 manifest=read(P/(group+'.csv'))
 pairs={r['key'] for r in manifest}
 check(len(pairs)==len(manifest)==count,group)
 runs=read(R/(group+'.csv'))
 seeds=['42069','42070']
 arms=['A','96x6']
 check(len(runs)==count*4 and {(r['key'],r['seed'],r['arm']) for r in runs}=={(k,s,n) for k in pairs for s in seeds for n in arms},'Missing or duplicate run')
 for k in pairs:
  check(len({(r['points'],r['moving']) for r in runs if r['key']==k})==1,'Mask mismatch '+k)
 for r in runs:
  check(0<=int(r['moving'])<=int(r['points']) and bool(r['dynamic'])==(int(r['moving'])>0),'Dynamic coverage')
  for k in ['overall','static','seconds','steps']+(['dynamic'] if r['dynamic'] else []):
   check(math.isfinite(float(r[k])) and float(r[k])>=0,k)
 result=[]
 for arm in arms:
  rows=[r for r in runs if r['arm']==arm]
  check(sum(bool(r['dynamic']) for r in rows)==dynamic_count*2,'Unexpected dynamic subset')
  def avg(k):return st.mean(float(r[k]) for r in rows if r[k])
  def p95(s=None):return st.quantiles([float(r['seconds']) for r in rows if s is None or r['seed']==s],n=100,method='inclusive')[94]
  v=dict(method=arm,dynamic_m=avg('dynamic'),static_m=avg('static'),overall_m=avg('overall'),mean_s=avg('seconds'),p95_s=p95(),steps=avg('steps'))
  if group=='validation10':
   v['p95_s']=st.mean(p95(s) for s in seeds)
   for label in ['FD','FS','BS']:v[label+'_m']=avg(label)
   v['three_way_m']=st.mean(v[k+'_m'] for k in ['FD','FS','BS'])
   bs=[r for r in read(R/'bnepe.csv') if r['arm']==arm]
   check(sorted(r['seed'] for r in bs)==seeds,'Missing seed score')
   v['dynamic_BNEPE']=st.mean(float(r['BNEPE']) for r in bs)
  result.append(v)
 return result
def main():
 for line in (P/'SHA256SUMS').read_text().splitlines():
  h,n=line.split('  ',1)
  check(hashlib.sha256((P/n).read_bytes()).hexdigest()==h,'Checksum: '+n)
 for group,file,n,d in [('pairs','DynamicNSF_table32.csv',30,18),('validation10','DynamicNSF_table32a.csv',100,100)]:
  result=analyze(group,n,d)
  ref=read(R/(group+'_summary.csv'))
  check(len(ref)==2,group)
  for a,b in zip(result,ref):
   check(a['method']==b['method'] and all(abs(a[k]-float(b[k]))<1e-6 for k in a if k!='method'),str(a))
  with (P/file).open('w',newline='',encoding='utf-8-sig') as f:
   w=csv.DictWriter(f,fieldnames=result[0]);w.writeheader();w.writerows(result)
  print('PASS',file,n*4,'archived runs. Dynamic EPE (m):',*[round(x['dynamic_m'],5) for x in result])
if __name__=='__main__':main()
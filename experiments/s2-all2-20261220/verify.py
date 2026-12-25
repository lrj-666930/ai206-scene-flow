import csv,statistics as st
from pathlib import Path
root=Path(__file__).resolve().parent
def read(f):return list(csv.DictReader((root/f).open(encoding='utf-8-sig')))
def index(folder,count):
 rows=read(folder+'/rows.csv')
 idx={(r['key'],r['seed'],r['method']):r for r in rows}
 assert len(idx)==len(rows)==count
 for s in read(folder+'/summary.csv'):
    a=[r for r in rows if r['split']==s['split'] and r['method']==s['method']]
    assert len(a)==(62 if s['split']=='test' else 30)
    assert len(set((r['key'],r['seed']) for r in a))==len(a)
    for k in ['overall','dynamic','static']:
        assert abs(1000*st.mean(float(r[k]) for r in a)-float(s[k+'_mm']))<.00051
    for k,f in [('sta','static'),('dyn','dynamic')]:
        if s.get(f+'_frozen_pct'):
            assert abs(100*sum(int(r[k+'_frozen']) for r in a)/sum(int(r[k+'_n']) for r in a)-float(s[f+'_frozen_pct']))<.00051
 print(folder,len(idx),'verified')
 return idx
o=index('Oracle_S2',460)
p=index('LocalP12',460)
q=index('LocalRelax',644)
for key,seed,n in o:
 if n!='A':continue
 v=[float(o[key,seed,j]['overall']) for j in 'ABCDE']
 assert all(x>=y-1e-9 for x,y in zip(v,v[1:]))
 for f in ['overall','dynamic','static']:
    for a,b in [('A','L6+S2'),('C','Oracle-C')]:
        assert o[key,seed,a][f]==p[key,seed,b][f]
    for a in ['L6+S2','P2+']:
        assert p[key,seed,a][f]==q[key,seed,a][f]
def avg(key,n,f):
 return st.mean(float(q[key,s,n][f])*1000 for s in ['42069','42070'])
for split in ['test','heldout']:
 keys=sorted({r['key'] for r in q.values() if r['split']==split})
 for base in ['P2+','L6+S2']:
    for f in ['overall','dynamic']:
        vals=sorted((avg(k,'ALL2',f)-avg(k,base,f),k) for k in keys)
        print(split,base,f,sum(v<0 for v,k in vals),vals[0],vals[-1])
        if split=='heldout' and f=='dynamic' and base=='P2+':
            for v,k in [vals[0],vals[-1]]:
                print(k,[round(avg(k,n,j),3) for n in [base,'ALL2'] for j in ['dynamic','static','overall']])

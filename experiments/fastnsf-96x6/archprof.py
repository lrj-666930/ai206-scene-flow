from pathlib import Path
import os,sys,csv,gc,shutil,hashlib
src=Path.cwd()
os.chdir('../final3')
out=Path('arch_profile');out.mkdir(exist_ok=True)
code=out/'code'
if not code.exists():shutil.copytree(src/'speed6/code',code)
s=(src/'speed6/code/accelerated.py').read_text().replace("            if reason=='M1_stop' or step==500: break","""            if LOCAL and step in (20,40):SNAP[step]=best_flow.detach().clone()
            if reason=='M1_stop' or step==500: break""").replace('        prediction = best_flow.detach()',"""        if LOCAL and step>=40:
            SNAP[step]=best_flow
            frozen=freeze('ALL2',p,dt,step)
            best_flow=torch.where(frozen[:,None],SNAP[20],best_flow)
        prediction = best_flow.detach()""")
assert 'torch.where(frozen' in s
s=s.replace('filter_size=128','filter_size=WIDTH').replace('layer_size=8','layer_size=DEPTH')
s=s.replace('        flow = forward(net,p)\n        dist','        ev[0].record()\n        flow = forward(net,p)\n        ev[1].record()\n        dist').replace('        (loss if reg is None else loss+reg(flow)).backward()','        ev[2].record()\n        objective=loss+reg(flow)\n        ev[3].record()\n        objective.backward()\n        ev[4].record()').replace('            updates += 1','            if step>10:\n                ev[5].record();ev[5].synchronize()\n                timings.append([ev[i].elapsed_time(ev[i+1]) for i in range(5)])\n            updates += 1').replace('range(1,501)','range(1,62)').replace('or step==500: break','or step==61: break')
(code/'accelerated.py').write_text(s)
sys.path.insert(0,str(code.resolve()))
from run_controls import *
import accelerated as ac
torch.set_num_threads(4)
torch.set_float32_matmul_precision('highest')
ac.WC,ac.WS=.05,.005
ac.FIXED=ac.FUSED=False
params={'ALL2':(.1,.2,.02)}
def freeze(mode,p,dt,t):
 end=ac.SNAP[t]
 if mode=='L6+S2' or t<20 or (mode!='P1' and t<40):return None
 early=ac.SNAP[20]
 norm=lambda x:torch.linalg.vector_norm(x,dim=1)
 if mode=='P1':return norm(early)<.05
 mid=ac.SNAP[40]
 xy=torch.floor(p[:,:2]/2).long()
 _,idx,cnt=torch.unique(xy[:,0]*1024+xy[:,1],return_inverse=True,return_counts=True)
 perm=idx.argsort(stable=True)
 def mean(v):return torch.segment_reduce(v[perm],'mean',lengths=cnt,unsafe=True)
 M,R,C=params[mode]
 frozen=(cnt>=20)&(mean(norm(mid))<M)&(mean(dt.torch_bilinear_distance(p+mid))<R)&(mean(norm(mid-early))<C)
 if mode in params:frozen &= mean(norm(end))<=.15
 return frozen[idx]
ac.freeze=freeze

w=src/'E_mlp.pkl'
assert sha(w)=='92364f21d68e47b24f6982cd81f74c4d734cc84bc95ca1484be0ffff0ab4142c'
model=pickle.loads(w.read_bytes())
pairs=list(csv.DictReader(open('manifests/pairs.csv')))
assert len(pairs)==30
assert sha(Path('manifests/pairs.csv'))=='3c63dac5746e8ba6dacd1f9a3f6752a3a3dd14e50963769b07b1a244f28f3f92'
arch=['128x8','112x8','96x8','80x8','64x8','128x7','128x6','128x5','128x4','96x6']
names=['A']+arch+[x+'_500' for x in arch]
ac.FIXED=ac.BF=True
ac.LOCAL=False
rec=[]
for r in pairs[::10]:
 c=base.load_pair(r);c['modified']=True
 base.prepare_dt(c,Path('/root/final3cache'))
 for n in arch:
    ac.WIDTH,ac.DEPTH=map(int,n.split('x'))
    ac.ev=[torch.cuda.Event(enable_timing=True,external=True) for i in range(6)]
    ac.timings=[]
    ac.accelerated(c,'G3',42069,model)
    assert len(ac.timings)==50
    rec.append(dict(name=n,key=r['key'],**dict(zip(['forward','distance','regularizer','backward','tracking_adam'],np.median(ac.timings,axis=0).tolist()))))
 csvout(Path('profile.csv'),rec)
print('PROFILE COMPLETE')


from pathlib import Path
import shutil,sys
if not Path('weightcode').exists():shutil.copytree('code','weightcode')
sys.path.insert(0,str(Path('weightcode').resolve()))
src=Path('weightcode/accelerated.py')
s=src.read_text()
if 'class LocalLoss' not in s:
 s=s.replace('def __init__(self, net, p, dt, optimizer):','def __init__(self, net, p, dt, optimizer, reg=None):').replace('        loss.backward()', '        (loss if reg is None else loss+reg(flow)).backward()').replace("        dt.D = c['dt_ref']", """        dt.D = c['dt_ref']
        reg = LocalLoss(p,dt) if c.get('modified') else None""").replace('GraphStep(net,p,dt,optimizer)','GraphStep(net,p,dt,optimizer,reg)').replace('if graph is None: loss.backward()', 'if graph is None: (loss if reg is None else loss+reg(flow)).backward()')
 s+="""
class LocalLoss:
    def __init__(self,p,dt):
        with torch.no_grad():
            grid=torch.floor(p[:,:2]/2).long()
            _,self.ids,cnt=torch.unique(grid[:,0]*1024+grid[:,1],return_inverse=True,return_counts=True)
            self.cnt=cnt
            d=dt.torch_bilinear_distance(p)
            avg=torch.zeros_like(cnt,dtype=d.dtype).index_add_(0,self.ids,d)/cnt
            self.st=((avg<.15)&(cnt>=20))[self.ids].float()
            self.mv=((avg>.25)&(cnt>=20))[self.ids].float()
    def __call__(self,f):
        mu=f.new_zeros((self.cnt.shape[0],3)).index_add_(0,self.ids,f)/self.cnt[:,None]
        d=(f-mu[self.ids].detach()).square().sum(1)
        return (.20*self.mv*((d+.0001).sqrt()-.01)+.10*self.st*((f.square().sum(1)+.0001).sqrt()-.01)).mean()
"""
 src.write_text(s)
s=src.read_text().replace('.20*self.mv','WC*self.mv').replace('.10*self.st','WS*self.st')
assert 'WC*self.mv' in s and 'WS*self.st' in s
src.write_text(s)
import accelerated
from run_controls import *
import json,os
root=Path.cwd()
out=root/'weights'
out.mkdir(exist_ok=True)
assert sha(Path('E_mlp.pkl'))=='92364f21d68e47b24f6982cd81f74c4d734cc84bc95ca1484be0ffff0ab4142c'
model=pickle.load(open('E_mlp.pkl','rb'))
weights={'G3':(0,0),'L0':(.2,.1),'L1':(.1,.05),'L2':(.05,.025),'L3':(.02,.01),'L4':(.05,0),'L5':(0,.01),'L6':(.05,.005)}
names=list(weights)
rows=read(Path('pairs.json'))+[r for r in read(HERE/'split_original.json') if r['split']=='test']
assert len(rows)==46
for r in rows:
 r['path']=str(Path('..')/('g3-d1-v1' if r['split']=='heldout' else 'fastnsf_adaptive')/'data'/(r['scene']+'.h5'))
 assert Path(r['path']).exists()
dump(out/'config.json',dict(weights=weights,rows=rows,names=names,seed=42069,gpu=torch.cuda.get_device_name(),loss=sha(src),torch=torch.__version__))
def call(c,n):
 c['modified']=n!='G3'
 accelerated.WC,accelerated.WS=weights[n]
 p,m,d,_=one(c,'G3' if c['modified'] else n,42069,model)
 m['model']=n
 m['wc'],m['ws']=weights[n]
 assert np.isfinite(p).all()
 return p,m,d
allrows=[]
for i,r in enumerate(rows):
 assert (root/'dt_cache'/(r['key']+'.pt')).is_file()
 c=load(r,root)
 if i==0:
    for n in names:call(c,n)
    print('warmup passed')
 order=names.copy()
 random.Random(int(r['a'])%100000).shuffle(order)
 preds={}
 for n in order:
    f=out/(r['key']+'_'+n)
    if (f/'metrics.json').exists():
        m=read(f/'metrics.json')
        p=np.load(f/'flow.npy')
    else:
        p,m,d=call(c,n)
        f.mkdir(exist_ok=True)
        np.save(f/'flow.npy',p)
        dump(f/'decisions.json',d)
        dump(f/'metrics.json',m)
    preds[n]=p
    allrows.append(m)
 for n,old in [('G3','G3'),('L0','G3_loss')]:
    orig=np.load(root/'trial'/(r['key']+'_'+old)/'flow.npy')
    print(n,np.array_equal(preds[n],orig),float(np.abs(preds[n]-orig).max()))
 print(i+1,r['key'],[round(m['total_seconds'],2) for m in allrows[-8:]])
 csvout(root/'weight_runs.csv',allrows)
 del c
print('COMPLETE')

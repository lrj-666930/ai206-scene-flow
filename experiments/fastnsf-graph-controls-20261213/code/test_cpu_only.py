"""CPU control-flow and buffer-aliasing checks. No GPU speed claims."""
import sys,types
from pathlib import Path
import json
import h5py
import torch
from unittest.mock import patch
sys.modules['FastGeodis']=types.ModuleType('FastGeodis')
import controls
from engine import run
base=controls.base
torch.set_num_threads(1)
DT,Net,Early=base.classes()
class TinyDT(DT):
    def __init__(self,*args):
        self.Vx=self.Vy=self.Vz=torch.tensor([-2.0])
        self.grid_factor=4.
class Replay:
    def __init__(self,net,p,dt,opt):
        self.net,self.p,self.dt,self.opt=net,p,dt,opt
        self.flow=torch.empty_like(p)
        self.loss=torch.empty(())
    def run(self):
        self.opt.zero_grad()
        f=self.net(self.p.unsqueeze(0)).squeeze(0)
        d=self.dt.torch_bilinear_distance(f+self.p)
        loss=d.mean()
        loss.backward()
        self.loss.copy_(loss.detach())
        self.flow.copy_(f.detach())
        return self.flow,d.detach(),self.loss
rows=json.loads(Path('split_original.json').read_text())
test=[x for x in rows if x['split']=='test']
assert len(test)==31
data=Path('../../../work/adaptive_data')
with h5py.File(data/(test[0]['scene']+'.h5')) as h:
    for x in test:
        assert x['a'] in h and x['b'] in h
        assert all(k in h[x['a']] for k in ('flow','flow_is_valid','flow_instance_id','ego_motion','ground_mask'))
    p=torch.tensor(h[test[0]['a']]['lidar'][:64,:3]).float().clamp(-1,1)
torch.manual_seed(7)
c=dict(p=p,q=p.clone(),dt_ref=torch.rand(17,17,17),row=test[0])
base.DEVICE='cpu'
base.sync=lambda:None
base.classes=lambda:(TinyDT,Net,Early)
for fixed in [False,True]:
    for seed in [42069,42070]:
        ref,met,_,_=run(c,'B' if fixed else 'A',seed,None)
        base.seedall(seed)
        net=Net(filter_size=128,act_fn='relu',layer_size=8)
        net.init_weights()
        opt=torch.optim.Adam(net.parameters(),lr=.008,weight_decay=0)
        dt=TinyDT();dt.D=c['dt_ref']
        flow,info,_=controls.optimize(net,p,dt,opt,fixed,Early(patience=10,min_delta=5e-5),Replay)
        assert torch.equal(flow,torch.from_numpy(ref))
        assert all(met[k]==info[k] for k in ('steps','updates','best_loss','best_step','reason'))
        if fixed: assert info['steps']==500
        else: assert info['reason']=='original_early_stop'
        print('PASS CPU mock replay:',seed,info['reason'],info['steps'],info['best_step'])
print('PASS 31 H5 frame-pair endpoint/label checks. No CUDA benchmark executed.')

"""M1 CUDA variants. Fixed-size continuation windows, no wall-clock cap."""
import time
import numpy as np
import torch
import baseline_adaptive as base
from core import M1State


class GraphStep:
    """One forward, DT, mean and backward. Adam keeps its exact eager math.

    Static gradient buffers are overwritten by the captured backward. Capturing
    with grad=None avoids accumulation; never clear these pointers on replay.
    Graphs are per run, after three actual eager steps on this side stream.
    """
    def __init__(self, net, p, dt, optimizer, reg=None):
        optimizer.zero_grad(set_to_none=True)
        self.graph = torch.cuda.CUDAGraph()
        self.graph.capture_begin()
        flow = forward(net,p)
        dist = dt.torch_bilinear_distance(p+flow)
        loss = dist.mean()
        (loss if reg is None else loss+reg(flow)).backward()
        self.graph.capture_end()
        self.outputs = flow.detach(), dist.detach(), loss.detach()

    def run(self):
        self.graph.replay()
        return self.outputs


def accelerated(c, variant, seed, policy):
    assert variant in ('G1','G2','G3')
    DT, Net, Early = base.classes()
    base.seedall(seed)
    p, q = c['p'], c['q']
    base.sync()
    start = time.perf_counter()
    stream = torch.cuda.Stream() if variant=='G3' else torch.cuda.current_stream()
    with torch.cuda.stream(stream):
        net = Net(filter_size=128, act_fn='relu', layer_size=8).to(base.DEVICE)
        net.init_weights()
        optimizer = torch.optim.Adam(net.parameters(), lr=.008, weight_decay=0,fused=True if FUSED else None)
        assert bool(optimizer.defaults["fused"])==FUSED
        mn = torch.floor(torch.minimum(p.min(0).values, q.min(0).values)*10-1)/10
        mx = torch.ceil(torch.maximum(p.max(0).values, q.max(0).values)*10+1)/10
        dt = DT(q, mn, mx, 10, base.DEVICE)
        dt.D = c['dt_ref']
        reg = LocalLoss(p,dt) if c.get('modified') else None
        base.sync()
        setup = time.perf_counter()-start
        ctl = M1State(500, first_steps=160, later_steps=160)
        early = Early(patience=10, min_delta=5e-5)
        idx = torch.linspace(0, len(p)-1, min(2048,len(p)), device=p.device).long()
        previous = observer = graph = None
        best_loss, best_flow, best_step = float('inf'), None, 0
        losses, decisions = [], []
        checks = skipped = replays = updates = 0
        ctrl_sec = capture_sec = 0.
        reason = 'max_steps'
        history_gpu = None
        for step in range(1,501):
            if variant=='G3' and step>3:
                if graph is None:
                    base.sync()
                    tick = time.perf_counter()
                    graph = GraphStep(net,p,dt,optimizer,reg)
                    base.sync()
                    capture_sec = time.perf_counter()-tick
                if FIXED and step==4: start_loop=time.perf_counter()
                flow, dist, loss = graph.run()
                replays += 1
            else:
                optimizer.zero_grad()
                flow = forward(net,p)
                dist = dt.torch_bilinear_distance(p+flow)
                loss = dist.mean()

            deferred = FIXED and step>3 or (not FIXED and variant!='G1' and ctl.base_stop is not None)
            if not deferred:
                # G3 reuses loss storage, so preserve the value for EarlyStopping.
                observed = loss.detach().clone() if graph is not None else loss.detach()
                value = float(observed)
                if not np.isfinite(value): raise RuntimeError('nonfinite loss')
                losses.append(value)
                if value<=best_loss:
                    best_loss, best_flow, best_step = value, flow.detach().clone(), step
                stopped = bool(early.step(observed))
            else:
                # No decisions possible inside an accepted window. Idempotent
                # history handling stays at the exact 20-step boundaries.
                if history_gpu is None:
                    history_gpu = torch.empty(500,device=p.device,dtype=loss.dtype)
                    best_gpu = loss.new_tensor(best_loss)
                    best_idx = torch.tensor(best_step,device=p.device)
                with torch.no_grad():
                    current = loss.detach()
                    history_gpu[step-1].copy_(current)
                    better = current<=best_gpu
                    torch.where(better, flow.detach(), best_flow, out=best_flow)
                    best_idx.masked_fill_(better,step)
                    torch.where(better,current,best_gpu,out=best_gpu)
                stopped = False

            action = 'none' if STOP or FIXED else ctl.observe(step,stopped)
            if action=='history':
                checks += 1
                skipped += 1
                observer.previous = flow.detach()[observer.idx].clone()
                decisions.append(dict(step=step,action='committed_continue',deadline=ctl.deadline))
            elif action=='decide':
                if deferred:
                    window = history_gpu[len(losses):step].cpu().tolist()
                    if not np.isfinite(window).all(): raise RuntimeError('nonfinite loss')
                    losses.extend(window)
                base.sync()
                tick = time.perf_counter()
                checks += 1
                if observer is None:
                    observer = base.Observer(p)
                    observer.previous = previous
                features = observer.extract(p,flow.detach(),dist.detach(),dt,losses,step,True)
                pred = np.asarray(policy.predict(features[None]))[0].reshape(-1)
                keep = ctl.decide(step,float(pred[-1]),.05)
                decisions.append(dict(step=step,action='continue' if keep else 'stop',
                    deadline=ctl.deadline,threshold_m=.05,features=features.tolist(),
                    requested_steps=ctl.last_window,effective_steps=ctl.deadline-step if keep else 0,
                    continuation_index=ctl.continuations,predicted_gain=pred.tolist()))
                if keep: early = Early(patience=10,min_delta=5e-5)
                else: reason = 'M1_stop'
                base.sync()
                ctrl_sec += time.perf_counter()-tick
            if not FIXED and step%10==0:
                previous = flow.detach()[idx].clone()
            if not STOP and (reason=='M1_stop' or step==500):
                STOP.append(step)
                SNAP[step]=best_flow.detach().clone()
                base.sync()
                STATS.append(time.perf_counter()-start)
                for mode in ['L6+S2','P1','P2','P2+']:
                    tic=time.perf_counter()
                    res=freeze(mode,p,dt,step)
                    base.sync()
                    RESULTS[mode]=(res,time.perf_counter()-tic)
            if step%20==0 or STOP==[step]: SNAP[step]=best_flow.detach().clone()
            if step==500: break
            if graph is None: (loss if reg is None else loss+reg(flow)).backward()
            optimizer.step()
            updates += 1
        if FIXED:
            base.sync()
            loop_ms=(time.perf_counter()-start_loop)*1000/497
        if history_gpu is not None:
            if len(losses)<step:
                tail = history_gpu[len(losses):step].cpu().tolist()
                if not np.isfinite(tail).all(): raise RuntimeError('nonfinite loss')
                losses.extend(tail)
            best_loss,best_step = float(best_gpu),int(best_idx)
        assert len(losses)==step
        prediction = best_flow.detach().cpu().numpy()
        base.sync()
        total = time.perf_counter()-start
    metric = dict(key=c['row']['key'],scene=c['row']['scene'],split=c['row']['split'],
        loop_ms=loop_ms if FIXED else None,method=variant,seed=seed,steps=step,updates=updates,best_step=best_step,base_stop=ctl.base_stop,
        reason=reason,total_seconds=total,setup_seconds=setup,checks=checks,skipped_checks=skipped,
        best_loss=best_loss,controller_seconds=ctrl_sec,graph_replays=replays,
        capture_seconds=capture_sec,backward_calls=updates+int(graph is not None),
        source_points=len(p),target_points=len(q))
    del graph,net,optimizer,dt,flow,dist,loss
    torch.cuda.empty_cache()
    return prediction,metric,decisions,[]

class LocalLoss:
    def __init__(self,p,dt):
        with torch.no_grad():
            grid=torch.floor(p[:,:2]/2).long()
            _,self.ids,cnt=torch.unique(grid[:,0]*1024+grid[:,1],return_inverse=True,return_counts=True)
            self.cnt=cnt
            d=dt.torch_bilinear_distance(p)
            self.perm=self.ids.argsort(stable=True)
            avg=torch.segment_reduce(d[self.perm],'mean',lengths=cnt,unsafe=True)
            self.st=((avg<.15)&(cnt>=20))[self.ids].float()
            self.mv=((avg>.25)&(cnt>=20))[self.ids].float()
    def __call__(self,f):
        mu=torch.segment_reduce(f.detach()[self.perm],'mean',lengths=self.cnt,unsafe=True)
        d=(f-mu[self.ids].detach()).square().sum(1)
        return (WC*self.mv*((d+.0001).sqrt()-.01)+WS*self.st*((f.square().sum(1)+.0001).sqrt()-.01)).mean()

def forward(net,p):
    if not BF:return net(p.unsqueeze(0)).squeeze(0)
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        y=net(p.unsqueeze(0)).squeeze(0)
        assert y.dtype==torch.bfloat16
    return y.float()

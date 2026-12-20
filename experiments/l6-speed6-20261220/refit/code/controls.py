"""Matched A and B500 CUDA Graph controls. Only the unchanged G3 uses a policy."""
import os
os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0')
import time
import torch
import numpy as np
import baseline_adaptive as base
from accelerated import GraphStep


def optimize(net, p, dt, optimizer, fixed, early, graph_cls=GraphStep):
    # Same per-pair graph as G3; Adam remains eager. Never alias graph outputs
    # across steps: both the early-stopping scalar and best flow need copies.
    cap = 500 if fixed else 5000
    graph = None
    capture = 0.
    best = float('inf')
    best_step = 0
    if fixed:
        best_device = p.new_tensor(float('inf'))
        index = torch.zeros((), dtype=torch.long, device=p.device)
        output = torch.zeros_like(p)
        finite = torch.ones((), dtype=torch.bool, device=p.device)
    for step in range(1, cap + 1):
        if step <= 3:
            optimizer.zero_grad()
            flow = net(p.unsqueeze(0)).squeeze(0)
            loss = dt.torch_bilinear_distance(p+flow).mean()
        else:
            if graph is None:
                base.sync()
                tick = time.perf_counter()
                graph = graph_cls(net, p, dt, optimizer)
                base.sync()
                capture = time.perf_counter()-tick
            flow, _, loss = graph.run()
        with torch.no_grad():
            if fixed:
                finite.logical_and_(torch.isfinite(loss))
                better = loss <= best_device
                torch.where(better, flow, output, out=output)
                index.masked_fill_(better, step)
                torch.where(better, loss, best_device, out=best_device)
                stop = False
            else:
                current = loss.detach().clone()
                value = float(current)
                if not np.isfinite(value):
                    raise RuntimeError('nonfinite loss')
                if value <= best:
                    best, output, best_step = value, flow.detach().clone(), step
                stop = bool(early.step(current))
        if stop or step == cap:
            break
        if graph is None:
            loss.backward()
        optimizer.step()
    if fixed:
        if not bool(finite):
            raise RuntimeError('nonfinite loss')
        best, best_step = float(best_device), int(index)
    data = dict(steps=step, updates=step-1, best_loss=best, best_step=best_step,
                graph_replays=max(0,step-3), capture_seconds=capture,
                backward_calls=step-1+int(graph is not None),
                reason='original_early_stop' if stop else 'max_steps')
    # Keep graph alive until CPU-ready timestamp as in G3.
    return output, data, graph


def control(c, name, seed):
    assert name in ('A_CG','B500_CG')
    DT, Net, Early = base.classes()
    base.seedall(seed)
    p, q = c['p'], c['q']
    base.sync()
    start = time.perf_counter()
    with torch.cuda.stream(torch.cuda.Stream()):
        net = Net(filter_size=128, act_fn='relu', layer_size=8).to(base.DEVICE)
        net.init_weights()
        optimizer = torch.optim.Adam(net.parameters(), lr=.008, weight_decay=0)
        mn = torch.floor(torch.minimum(p.min(0).values,q.min(0).values)*10-1)/10
        mx = torch.ceil(torch.maximum(p.max(0).values,q.max(0).values)*10+1)/10
        dt = DT(q,mn,mx,10,base.DEVICE)
        dt.D = c['dt_ref']
        base.sync()
        setup = time.perf_counter()-start
        output, m, graph = optimize(net,p,dt,optimizer,name=='B500_CG',Early(patience=10,min_delta=5e-5))
        pred = output.detach().cpu().numpy()
        base.sync()
        total = time.perf_counter()-start
    m.update(key=c['row']['key'], scene=c['row']['scene'], split=c['row']['split'],
             seed=seed, model=name, total_seconds=total, setup_seconds=setup,controller_calls=0)
    del graph, output, net, dt, optimizer
    torch.cuda.empty_cache()
    return pred,m

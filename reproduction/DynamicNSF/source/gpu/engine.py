"""Real synchronized, wall-clock bounded FastNSF runs; no GT in decisions.

CF changes source sample only. Full target DT and network/Adam survive switch.
All exported states have actually been evaluated on ALL source points.
"""
import hashlib
import time
import numpy as np
import torch
import baseline_adaptive as base
from core import M1State, spatial_sample


def fingerprint(net):
    return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes()
                                  for v in net.state_dict().values())).hexdigest()


def run(c, method, seed, budget, config=None, policy=None, reference_cap=None,
        diagnostics=False, audit=False):
    config = config or {}
    assert method in ['A', 'M1', 'FULL', 'CF', 'B']
    if method == 'M1' and policy is None:
        raise ValueError('M1 requires archived trained policy')
    if budget is not None and budget <= 0:
        raise ValueError('Budget must be positive')
    DT, Net, Early = base.classes()
    base.seedall(seed)
    p, q = c['p'], c['q']
    # Any fingerprinting is an audit-only extra run; it is never timed as formal.
    base.sync()
    started = time.perf_counter()
    net = Net(filter_size=128, act_fn='relu', layer_size=8).to(base.DEVICE)
    net.init_weights()
    optimizer = torch.optim.Adam(net.parameters(), lr=.008, weight_decay=0)
    initial = fingerprint(net) if audit else None
    mn = torch.floor(torch.minimum(p.min(0).values, q.min(0).values)*10-1)/10
    mx = torch.ceil(torch.maximum(p.max(0).values, q.max(0).values)*10+1)/10
    dt = DT(q, mn, mx, 10, base.DEVICE)
    # Fresh DT construction cost above is charged. A fixed GT-free reference
    # map makes all methods see precisely the same nondeterministic transform.
    dt.D = c['dt_ref']
    base.sync()
    setup_seconds = time.perf_counter()-started
    sample_seconds = 0.
    ps, weights, sample_info = p, None, {}
    if method == 'CF':
        tick = time.perf_counter()
        indices, weight, sample_info = spatial_sample(
            p.detach().cpu().numpy(), config['points'], seed+100000)
        idx = torch.tensor(indices, device=base.DEVICE)
        weights = torch.tensor(weight, dtype=p.dtype, device=base.DEVICE)
        ps = p[idx]
        base.sync()
        sample_seconds = time.perf_counter()-tick
    cap = reference_cap or (5000 if method == 'A' else 500 if method in ['M1','B'] else 10000)
    control = M1State(cap, first_steps=config.get('first_steps',160),
                      later_steps=config.get('later_steps'))
    early = Early(patience=10, min_delta=5e-5)
    observer = None
    previous = None
    history_idx = torch.linspace(0, len(p)-1, min(2048, len(p)), device=base.DEVICE).long()
    losses, decisions, trace, snapshots = [], [], [], []
    best_loss, best_flow, best_step = float('inf'), None, 0
    full_evals = coarse_evals = updates = checks = skipped = 0
    phase_seconds = dict(coarse=0., dense=0., full_check=0., controller=0.)
    costs = dict(coarse=[], dense=[], full_check=[])
    reserve = float(config.get('export_reserve', .02))
    phase_boundary = None
    limit = float('inf') if budget is None else budget
    coarse_until = (setup_seconds+sample_seconds + max(0., limit-setup_seconds-sample_seconds)
                    *config.get('fraction', .5))
    reason = 'max_steps'
    dense_started = False
    base_stop = None

    def elapsed():
        base.sync()
        return time.perf_counter()-started

    def estimate(phase):
        # Conservative recent maximum. Kernels are non-preemptible; any overrun
        # is still measured and reported rather than silently truncating time.
        return max(costs[phase][-8:], default=.003)

    for step in range(1, cap+1):
        now = elapsed()
        coarse = (method == 'CF' and step > 1 and not dense_started
                  and step <= max(1,int(cap*config.get('fraction',.5)))
                  and now+estimate('coarse') < coarse_until)
        phase = 'coarse' if coarse else 'dense'
        if best_flow is not None and now+estimate(phase)+reserve >= limit:
            reason = 'wall_budget'
            break
        if method == 'CF' and step > 1 and not coarse and not dense_started:
            dense_started = True
            phase_boundary = step
            decisions.append(dict(step=step, action='switch_full', seconds=now))
        tick = time.perf_counter()
        nested_seconds = 0.
        optimizer.zero_grad()
        src = ps if coarse else p
        flow = net(src.unsqueeze(0)).squeeze(0)
        dist = dt.torch_bilinear_distance(src+flow)
        loss = (dist*weights).sum() if coarse else dist.mean()
        value = float(loss.detach())
        if not np.isfinite(value):
            raise RuntimeError('Nonfinite optimization loss')
        coarse_evals += int(coarse)
        full_evals += int(not coarse)
        stopped = False
        if not coarse:
            losses.append(value)
            if value <= best_loss:
                best_loss, best_flow, best_step = value, flow.detach().clone(), step
            stopped = bool(early.step(loss.detach()))
            if stopped and base_stop is None:
                base_stop = step
        # Every coarse checkpoint is measured on the full cloud. Its cost is
        # charged; its full loss can be compared with other full checkpoints.
        if coarse and coarse_evals % int(config.get('checkpoint_interval',20)) == 0:
            if elapsed()+estimate('full_check')+reserve < limit:
                tcheck = time.perf_counter()
                with torch.no_grad():
                    full_flow = net(p.unsqueeze(0)).squeeze(0)
                    full_loss = float(dt.torch_bilinear_distance(p+full_flow).mean())
                    if full_loss <= best_loss:
                        best_loss, best_flow, best_step = full_loss, full_flow.clone(), step
                base.sync()
                dtcheck = time.perf_counter()-tcheck
                phase_seconds['full_check'] += dtcheck
                costs['full_check'].append(dtcheck)
                nested_seconds += dtcheck
        if method == 'A' and stopped:
            reason = 'original_early_stop'
        if method == 'M1':
            action = control.observe(step, stopped)
            if action != 'none':
                tcheck = time.perf_counter()
                checks += 1
                if observer is None:
                    observer = base.Observer(p)
                    observer.previous = previous
                if action == 'history':
                    observer.previous = flow.detach()[observer.idx].clone()
                    skipped += 1
                    decisions.append(dict(step=step, action='committed_continue',
                                          deadline=control.deadline, seconds=elapsed()))
                else:
                    features = observer.extract(p, flow.detach(), dist.detach(), dt,
                                                losses, step, True)
                    pred = np.asarray(policy.predict(features[None]))[0].reshape(-1)
                    threshold = config.get('threshold_m', .05)
                    keep = control.decide(step, float(pred[-1]), threshold)
                    decisions.append(dict(step=step, action='continue' if keep else 'stop',
                        deadline=control.deadline, threshold_m=threshold, features=features.tolist(),
                        requested_steps=control.last_window,
                        effective_steps=control.deadline-step if keep else 0,
                        continuation_index=control.continuations,
                        predicted_gain=pred.tolist(), seconds=elapsed()))
                    if keep:
                        early = Early(patience=10, min_delta=5e-5)
                    else:
                        reason = 'M1_stop'
                base.sync()
                controller_cost = time.perf_counter()-tcheck
                phase_seconds['controller'] += controller_cost
                nested_seconds += controller_cost
            if step % 10 == 0:
                previous = flow.detach()[history_idx].clone()
        if diagnostics and (step % 10 == 0 or (stopped and method=='A') or step == cap):
            # Keep cheap GPU snapshots; all GT scoring happens AFTER the timer.
            snapshots.append((dict(step=step, phase=phase, seconds=elapsed(),
                optimization_loss=value, full_best_loss=best_loss, best_step=best_step,
                ),best_flow.detach().clone()))
        should_stop = reason in ['original_early_stop','M1_stop'] or step == cap
        # Do not start an update likely to overrun. The exported state was
        # already observed, so skipping this update does not invent a checkpoint.
        if not should_stop and elapsed()+estimate(phase)+reserve < limit:
            loss.backward()
            optimizer.step()
            updates += 1
        elif not should_stop:
            reason = 'wall_budget'
            should_stop = True
        base.sync()
        cost = time.perf_counter()-tick
        # Exclude separately charged controller/check costs from decomposition.
        costs[phase].append(max(0.,cost-nested_seconds))
        phase_seconds[phase] += cost
        if should_stop:
            break
    # Includes device->host transfer and a fully ready, full-cloud output.
    prediction = best_flow.detach().cpu().numpy()
    total = elapsed()
    measured_step = coarse_evals+full_evals
    if diagnostics:
        if not snapshots or snapshots[-1][0]['step']!=measured_step:
            snapshots.append((dict(step=measured_step,phase=phase,seconds=total,
                optimization_loss=value,full_best_loss=best_loss,best_step=best_step),best_flow.detach()))
        for state, snapshot in snapshots:
            array=snapshot.cpu().numpy()
            metrics, objects=base.score(array,c)
            trace.append(dict(state,predicted_motion=float(np.linalg.norm(array,axis=1).mean()),**metrics,
                **{f'epe_vehicle_{k}':next((o['dynamic_epe'] for o in objects if o['instance']==k),None)
                   for k in [81,52]}))
    row = dict(key=c['row']['key'], scene=c['row']['scene'], split=c['row']['split'],
        method=method, seed=seed, budget=budget, steps=measured_step, updates=updates,
        best_step=best_step, base_stop=base_stop, reason=reason, total_seconds=total,
        setup_seconds=setup_seconds, sample_seconds=sample_seconds,
        overshoot_seconds=max(0.,total-limit), unused_seconds=max(0.,limit-total) if budget else 0.,
        coarse_points=len(ps) if method=='CF' else len(p), source_points=len(p),
        target_points=len(q), coarse_evals=coarse_evals, dense_evals=full_evals,
        phase_boundary=phase_boundary, checks=checks, skipped_checks=skipped,
        best_loss=best_loss, diagnostics=diagnostics, audit=audit,
        init_sha256=initial, sampling=sample_info, **{f'{k}_seconds':v for k,v in phase_seconds.items()})
    # Report the exclusive residual too: total minus nested categories. Dense
    # and coarse timers include checkpoints/controller and are explicitly nested.
    row['optimization_inclusive_seconds'] = phase_seconds['coarse']+phase_seconds['dense']
    row['extra_full_check_seconds'] = phase_seconds['full_check']
    row['coarse_seconds_exclusive'] = max(0.,phase_seconds['coarse']-phase_seconds['full_check'])
    row['dense_seconds_exclusive'] = max(0.,phase_seconds['dense']-phase_seconds['controller'])
    del net, optimizer, dt, flow, dist, loss, best_flow
    torch.cuda.empty_cache()
    return prediction, row, decisions, trace

"""Reproducible data audit -> validation -> frozen test -> separate diagnostics."""
import argparse
import csv
import hashlib
import json
import os
import pickle
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def csvout(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def inspect(args):
    import h5py
    import numpy as np
    rows = read(args.split)
    scenes = []
    resolved = []
    for scene in sorted({r['scene'] for r in rows}):
        path = Path(args.data)/f'{scene}.h5'
        selected = [dict(r, path=str(path.resolve())) for r in rows if r['scene']==scene]
        if not path.exists():
            raise FileNotFoundError(path)
        with h5py.File(path) as h:
            fields = set()
            for row in selected:
                # Read EXACT selected endpoints; sampled files have gaps.
                s, t = h[row['a']], h[row['b']]
                for name in ['lidar','flow','ego_motion','flow_is_valid','flow_instance_id','ground_mask']:
                    if name not in s:
                        raise ValueError(f'{path.name}:{row["a"]} missing {name}')
                if any(name not in t for name in ['lidar','ground_mask']):
                    raise ValueError('Target fields missing')
                if row['split'] in ['val','test'] and 'eval_mask' not in s:
                    raise ValueError('Published evaluation mask missing')
                x = s['lidar'][:,:3]
                mask = ~s['ground_mask'][:].ravel().astype(bool)
                mask &= np.isfinite(x).all(1)
                mask &= ((x >= [-51.2,-51.2,-3]) & (x <= [51.2,51.2,3])).all(1)
                row['source_points_audit'] = int(mask.sum())
                row['dt_seconds'] = (int(row['b'])-int(row['a']))/1e9
                fields.update(s.keys())
                if row['dt_seconds'] <= 0 or not mask.any():
                    raise ValueError('Invalid endpoints or empty input')
        scenes.append(dict(scene=scene, split=selected[0]['split'], pairs=len(selected),
                           bytes=path.stat().st_size, sha256=digest(path), fields=sorted(fields)))
        resolved.extend(selected)
    assignments = {}
    for r in resolved:
        assignments.setdefault(r['scene'], set()).add(r['split'])
    assert all(len(v)==1 for v in assignments.values()), 'Scene split leakage'
    dump(args.out/'split_resolved.json', resolved)
    protocol = read(HERE/'protocol.json')
    ntest = sum(r['split']=='test' for r in rows)
    nval = sum(r['split']=='val' for r in rows)
    scale = dict(validation_runs=nval*len(protocol['seeds'])*len(protocol['budgets_seconds'])*
                 (3+len(protocol['coarse_candidates'])),
                 formal_timed_runs=ntest*len(protocol['seeds'])*len(protocol['budgets_seconds'])*
                 len(protocol['methods'])*protocol['timing_repeats'],
                 reference_runs=ntest*len(protocol['seeds'])*3)
    dump(args.out/'data_inventory.json', dict(scenes=scenes, expected_scale=scale,
          status='input_data_verified_not_GPU_measured', source_split_sha256=digest(args.split)))
    print(json.dumps(dict(scenes=scenes, expected_scale=scale), ensure_ascii=False), flush=True)


def stamp(args):
    sources = {str(p.relative_to(HERE)):digest(p) for p in sorted(HERE.rglob('*.py'))}
    sources['protocol.json'] = digest(HERE/'protocol.json')
    sources['models/M0.pkl'] = digest(HERE/'models/M0.pkl')
    path = args.out/'code_fingerprint.json'
    if path.exists() and read(path) != sources:
        raise RuntimeError('Source changed: use a fresh output directory; never mix measurements')
    dump(path, sources)


def environment(args):
    import torch
    import importlib.metadata as md
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; CPU tests do not count as FastNSF measurements')
    packages = {}
    for p in ['torch','numpy','scipy','scikit-learn','h5py','FastGeodis']:
        try:
            packages[p] = md.version(p)
        except md.PackageNotFoundError:
            packages[p] = 'missing'
    revision=subprocess.run(['git','rev-parse','HEAD'],cwd=HERE,text=True,capture_output=True).stdout.strip()
    if not revision and (HERE/'code_version.json').exists():
        revision=read(HERE/'code_version.json')['commit']
    dump(args.out/'environment.json', dict(python=sys.version, platform=sys.platform,
        gpu=torch.cuda.get_device_name(), vram_bytes=torch.cuda.get_device_properties(0).total_memory,
        packages=packages, torch_cuda=torch.version.cuda,
        git_commit=revision))


def gpu_stage(args):
    import numpy as np
    import baseline_adaptive as base
    from engine import run
    from core import finite_mean
    stamp(args)
    environment(args)
    rows = read(args.out/'split_resolved.json')
    protocol = read(HERE/'protocol.json')
    with (HERE/'models/M0.pkl').open('rb') as f:
        policy = pickle.load(f)
    seeds = protocol['seeds']
    if args.stage in ['smoke','audit','validate']:
        rows = [r for r in rows if r['split']=='val']
    else:
        rows = [r for r in rows if r['split']=='test']
    if args.stage=='smoke':
        rows, seeds = rows[:1], seeds[:1]
    if args.stage=='audit':
        rows=rows[:3]
    audit_comparisons=[]
    frozen = read(args.out/'frozen.json') if args.stage in ['evaluate','diagnose'] else None
    records=[]
    for row in rows:
        c=base.load_pair(row)
        base.prepare_dt(c,args.out)
        # Explicit untimed warm-up; cannot be used in formal totals.
        run(c,'FULL',seeds[0],None,reference_cap=3)
        if args.stage=='audit':
            import reference_mlp_opt as old
            for seed in seeds:
                for method in ['A','M1','B']:
                    pred, met, _, _=run(c,method,seed,None,policy=policy,audit=True)
                    folder=args.out/'audit_reference'
                    oldmet,_,_=old.run(c,method,seed,folder,policy=policy,cap=500,predict=True)
                    archived=np.load(folder/'runs'/f'{row["key"]}_{seed}_{method}'/'prediction.npz')['residual_flow']
                    equal=np.array_equal(pred,archived)
                    passed=bool(equal and met['steps']==oldmet['steps'] and met['best_step']==oldmet['best_step']
                                and met['init_sha256']==oldmet['init_sha256'])
                    audit_comparisons.append(dict(key=row['key'],seed=seed,method=method,passed=passed,
                        pointwise_equal=equal,steps_new=met['steps'],steps_old=oldmet['steps'],
                        max_abs_difference=float(np.max(np.abs(pred-archived)))))
                    dump(args.out/'equivalence_audit.json',audit_comparisons)
                    if not passed:
                        raise RuntimeError('Unbounded baseline equivalence failed; do not run formal comparisons')
            continue
        tasks=[]
        for seed in seeds:
            if args.stage=='references':
                tasks += [(seed,m,None,{},0,500 if m!='A' else 5000,False) for m in ['A','M1','B']]
            elif args.stage=='smoke':
                tasks += [(seed,m,.5,protocol['coarse_candidates'][0],0,None,False)
                          for m in protocol['methods']]
            elif args.stage=='validate':
                for budget in protocol['budgets_seconds']:
                    tasks += [(seed,m,budget,{},0,None,False) for m in ['A','M1','FULL']]
                    tasks += [(seed,'CF',budget,cfg,0,None,False) for cfg in protocol['coarse_candidates']]
            elif args.stage=='evaluate':
                for repeat in range(protocol['timing_repeats']):
                    for budget in protocol['budgets_seconds']:
                        tasks += [(seed,m,budget,frozen['config'] if m=='CF' else {},repeat,None,False)
                                  for m in protocol['methods']]
            elif args.stage=='diagnose':
                # Known failure endpoints plus deterministic first two frames.
                if row not in rows[:2] and row['a'] not in ['315966113460081000','315966107460266000']:
                    continue
                tasks += [(seed,m,1.,frozen['config'] if m=='CF' else {},0,None,True)
                          for m in protocol['methods']]
        random.Random(int(row['a'])%100000).shuffle(tasks)
        for seed,method,budget,config,repeat,cap,diagnostics in tasks:
            suffix = f"n{config.get('points',0)}_f{config.get('fraction',0)}" if method=='CF' else 'default'
            name=f"{row['key']}_{seed}_{method}_{budget}_{suffix}_r{repeat}"
            folder=args.out/args.stage/name
            if (folder/'metrics.json').exists():
                records.append(read(folder/'metrics.json'))
                continue
            prediction, met, decisions, trace=run(c,method,seed,budget,config,policy,cap,diagnostics)
            score,objects=base.score(prediction,c)
            met.update(score)
            met.update(config=config,repeat=repeat,run_id=name,stage=args.stage)
            folder.mkdir(parents=True,exist_ok=True)
            # Metrics written LAST as the resume completion marker.
            np.savez_compressed(folder/'prediction.npz',residual_flow=prediction,
                                source_indices=c['indices'],best_step=met['best_step'])
            dump(folder/'decisions.json',decisions)
            csvout(folder/'trace.csv',trace)
            csvout(folder/'objects.csv',objects)
            dump(folder/'metrics.json',met)
            records.append(met)
            print(json.dumps(met,ensure_ascii=False),flush=True)
        del c
    csvout(args.out/f'{args.stage}_runs.csv',records)
    if args.stage=='validate':
        candidates=[]
        for cfg in protocol['coarse_candidates']:
            group=[r for r in records if r['method']=='CF' and r['config']==cfg]
            expected=len(rows)*len(seeds)*len(protocol['budgets_seconds'])
            if len(group)!=expected:
                raise RuntimeError('Incomplete validation candidate')
            candidates.append(dict(config=cfg,epe_dynamic=finite_mean(r['epe_dynamic'] for r in group),
                                   seconds=finite_mean(r['total_seconds'] for r in group)))
        chosen=min(candidates,key=lambda r:(r['epe_dynamic'],r['seconds']))
        dump(args.out/'frozen.json',dict(config=chosen['config'],validation_candidates=candidates,
              selection=protocol['selection'],test_used=False,protocol_sha256=digest(HERE/'protocol.json')))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=['inspect','smoke','audit','validate','references','evaluate','diagnose'])
    p.add_argument('--data',type=Path)
    p.add_argument('--split',type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.stage=='inspect':
        if not args.data or not args.split:
            p.error('inspect needs --data and --split; preserve original endpoint manifest')
        inspect(args)
    else:
        gpu_stage(args)


if __name__=='__main__':
    main()

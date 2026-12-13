"""Posthoc display coverage only; never changes validation or formal policies."""
import argparse,json,os,pickle,sys
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
ROOT=Path(__file__).resolve().parent
OUT=args.out
os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0')
sys.path.insert(0,str(ROOT))
import numpy as np
import baseline_adaptive as base
from engine import run
from core import failure_flags


def read(path):return json.loads(Path(path).read_text())


scale=read(OUT/'data_inventory.json')['expected_scale']
assert len(list((OUT/'evaluate').glob('*/metrics.json')))==scale['formal_timed_runs']
assert len(list((OUT/'references').glob('*/metrics.json')))==scale['reference_runs']
rows={r['key']:r for r in read(OUT/'split_resolved.json') if r['split']=='test'}
refs={(r['key'],r['seed'],r['method']):r for r in
      [read(p) for p in (OUT/'references').glob('*/metrics.json')]}
seed=42069
def category(key):
    a,b=(refs[key,seed,m]['epe_dynamic'] for m in ['A','B'])
    if a<=.2:return 'original_success'
    if failure_flags(a,b,b)['recoverable']:return 'recoverable_by_B500'
    return 'not_repaired_by_B500'

existing={read(p)['key'] for p in (OUT/'diagnose').glob('*/metrics.json')}
additional=[]
coverage={category(k) for k in existing}
missing=[]
for target in ['original_success','recoverable_by_B500','not_repaired_by_B500']:
    if target in coverage:continue
    candidates=[k for k in sorted(rows) if category(k)==target]
    if candidates:
        additional.append(candidates[0]);coverage.add(target)
    else:missing.append(target)
policy=pickle.load((ROOT/'models/M0.pkl').open('rb'))
frozen=read(OUT/'frozen.json')['config']
for key in additional:
    c=base.load_pair(rows[key]);base.prepare_dt(c,OUT)
    run(c,'FULL',seed,None,reference_cap=3)
    for method in ['A','M1','FULL','CF']:
        config=frozen if method=='CF' else {}
        suffix=f"n{config['points']}_f{config['fraction']}" if method=='CF' else 'default'
        name=f'{key}_{seed}_{method}_1.0_{suffix}_r0'
        folder=OUT/'diagnose'/name
        if (folder/'metrics.json').exists():continue
        pred,met,decisions,trace=run(c,method,seed,1.,config,policy,diagnostics=True)
        scores,objects=base.score(pred,c)
        met.update(scores);met.update(config=config,repeat=0,run_id=name,stage='diagnose',case_type=category(key))
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'prediction.npz',residual_flow=pred,source_indices=c['indices'],best_step=met['best_step'])
        base.dump(folder/'decisions.json',decisions);base.csvout(folder/'trace.csv',trace)
        base.csvout(folder/'objects.csv',objects);base.dump(folder/'metrics.json',met)
        print(json.dumps(met),flush=True)
all_keys=existing|set(additional)
base.dump(OUT/'case_manifest.json',dict(selection='Posthoc display only; no test tuning',
    cases=[dict(key=k,category=category(k)) for k in sorted(all_keys)],missing_categories=missing,
    additional_keys=additional))
base.csvout(OUT/'diagnose_runs.csv',[read(p) for p in sorted((OUT/'diagnose').glob('*/metrics.json'))])
print('CASE_COVERAGE_COMPLETE',sorted(coverage),flush=True)

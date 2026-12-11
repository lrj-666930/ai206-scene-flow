"""Export fitted preprocessing and version metadata after measured GPU work."""
import argparse,hashlib,importlib.metadata,json,pickle,platform,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np


def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,required=True)
    ap.add_argument('--source',type=Path,required=True);a=ap.parse_args();r=a.results
    models=[]
    for name in ['M0','M3','M4']:
        model=pickle.load((r/f'{name}.pkl').open('rb'));scaler,mlp=model.steps[0][1],model.steps[1][1]
        models.append(dict(model=name,input_mean=scaler.mean_.tolist(),input_scale=scaler.scale_.tolist(),
            input_variance=scaler.var_.tolist(),hidden=list(mlp.hidden_layer_sizes),output_dimensions=int(mlp.n_outputs_),
            parameter_count=int(sum(w.size for w in mlp.coefs_)+sum(b.size for b in mlp.intercepts_)),
            fit_iterations=int(mlp.n_iter_),random_seed=mlp.random_state,alpha=mlp.alpha,
            targets_scaled=False,weights_sha256=hashlib.sha256((r/f'{name}.pkl').read_bytes()).hexdigest()))
    dump(r/'preprocessing.json',models)
    versions={name:importlib.metadata.version(name) for name in ['torch','numpy','scipy','scikit-learn','h5py','FastGeodis']}
    versions.update(python=sys.version,platform=platform.platform(),
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
        recorded_utc=datetime.now(timezone.utc).isoformat())
    dump(r.parent/'environment_current.json',versions)
    code=Path(__file__).resolve().parent
    hashes={p.relative_to(code).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in code.rglob('*') if p.is_file() and p.suffix in ['.py','.json','.sh','.txt'] and '__pycache__' not in p.parts}
    dump(r.parent/'experiment_version.json',dict(formal_engine_commit='f91494a460e116e9fc9a89e477a66c150cf12bae',
        baseline_source_sha256='d2a5553cc23f3849e01de47105192ac0543aada99ee8f947463ec74c09e8d9a2',
        source_upstream='OpenSceneFlow 72d2672a5dc74023a63849204c76c4d223734ff4',
        final_driver_changes='Optional --modes entry and second-seed vehicle81 diagnostics; default formal behavior unchanged',
        code_sha256=hashes))
    cache=[]
    for f in (r/'repeat_0'/'runs').glob('*_M0/metrics.json'):
        met=json.loads(f.read_text());p=a.source/'dt_cache'/f'{met["key"]}.pt'
        cache.append(dict(key=met['key'],path=str(p),file_bytes=p.stat().st_size,
            tensor_sha256=met['dt_sha256'],hash_definition='contiguous distance-field tensor numpy bytes, not torch file bytes'))
    cache=list({x['key']:x for x in cache}.values())
    dump(r/'dt_cache_manifest.json',cache)
    dump(r/'execution_inventory.json',dict(
        formal=sum(len(list((r/f'repeat_{i}'/'runs').glob('*/metrics.json'))) for i in [0,1]),
        validation=len(list((r/'validation').glob('*/runs/*/metrics.json'))),
        equivalence=len(list((r/'equivalence'/'runs').glob('*/metrics.json'))),
        diagnostic=len(list((r/'diagnostics'/'runs').glob('*/metrics.json'))),
        warmup=len(list((r/'warmup'/'runs').glob('*/metrics.json'))),
        prediction_files=len(list(r.rglob('prediction.npz')))))
    print('METADATA_COMPLETE',len(models),'models',len(cache),'test DT identities')


if __name__=='__main__':main()

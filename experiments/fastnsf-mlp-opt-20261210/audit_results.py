"""Audit every measured run, prediction and engineering equivalence."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,required=True)
    ap.add_argument('--source',type=Path,required=True);a=ap.parse_args();r=a.results
    with (r/'formal.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    checks=[];equiv=[];archive=[]
    expected=read(r/'formal_complete.json')
    assert len(rows)==expected['pairs']*len(expected['seeds'])*len(expected['modes'])*expected['repeats']
    identities=[(x['key'],x['seed'],x['mode'],x['repeat']) for x in rows]
    assert len(set(identities))==len(rows)
    for x in rows:
        folder=r/f'repeat_{x["repeat"]}'/'runs'/f'{x["key"]}_{x["seed"]}_{x["mode"]}'
        met=read(folder/'metrics.json');dec=read(folder/'decisions.json')
        assert not met['profile'] and met['steps']>0
        assert met['best_step']<=met['steps']
        if x['mode']!='A':assert met['steps']<=500
        assert met['total_seconds']>=met['check_seconds']>=0
        assert all(np.isfinite(met[k]) for k in ['epe_all','epe_dynamic','epe_static','total_seconds'])
        if x['repeat']=='0':
            pred=np.load(folder/'prediction.npz');flow=pred['residual_flow'];idx=pred['source_indices']
            assert flow.shape==(len(idx),3) and np.isfinite(flow).all()
            assert int(pred['best_step'])==met['best_step']
        if x['mode'] in ['M1','M2']:
            ref=r/f'repeat_{x["repeat"]}'/'runs'/f'{x["key"]}_{x["seed"]}_M0'
            m0=read(ref/'metrics.json');d0=read(ref/'decisions.json')
            same_actions=[(d['step'],d['action']) for d in dec]==[(d['step'],d['action']) for d in d0]
            assert same_actions and m0['steps']==met['steps'] and m0['best_step']==met['best_step']
            assert m0['init_sha256']==met['init_sha256'] and m0['dt_sha256']==met['dt_sha256']
            err=0.
            if x['repeat']=='0':
                ref_flow=np.load(ref/'prediction.npz')['residual_flow']
                err=float(np.max(np.abs(flow-ref_flow)));assert err<=1e-6
            feat_err=0.
            for aa,bb in zip(d0,dec):
                if 'features' in bb:
                    feat_err=max(feat_err,float(np.max(np.abs(np.asarray(aa['features'])-bb['features']))))
            assert feat_err<=1e-5
            equiv.append(dict(key=x['key'],seed=int(x['seed']),repeat=int(x['repeat']),mode=x['mode'],
                max_flow_difference=err if x['repeat']=='0' else None,max_feature_difference=feat_err,
                same_actions=same_actions,same_steps=True,same_best_step=True,same_initialization=True,same_dt=True))
        if x['mode']=='M0' and x['repeat']=='0':
            old=a.source/'runs'/f'{x["key"]}_{x["seed"]}_E_mlp'
            om=read(old/'metrics.json');op=np.load(old/'prediction.npz')['residual_flow']
            err=float(np.max(np.abs(flow-op)));assert err<=1e-6
            assert om['steps']==met['steps']
            archive.append(dict(key=x['key'],seed=int(x['seed']),max_flow_difference=err,same_steps=True))
        checks.append(dict(key=x['key'],seed=int(x['seed']),mode=x['mode'],repeat=int(x['repeat']),passed=True))
    for key,seed,mode,rep in identities:
        if rep!='1':continue
        m0=read(r/'repeat_0'/'runs'/f'{key}_{seed}_{mode}'/'metrics.json')
        m1=read(r/'repeat_1'/'runs'/f'{key}_{seed}_{mode}'/'metrics.json')
        assert m0['steps']==m1['steps'] and abs(m0['epe_dynamic']-m1['epe_dynamic'])<=1e-7
    frozen=read(r/'configs_frozen.json');selection=read(r/'validation_selection.json')
    assert selection['test_not_used'] and frozen==selection['chosen']
    provenance=read(r/'training_provenance.json')
    split=read(a.source/'split.json');test_scenes={x['scene'] for x in split if x['split']=='test'}
    assert not (set(provenance['train_scenes']+provenance['val_scenes']) & test_scenes)
    result=dict(passed=True,formal_runs=len(checks),engineering_comparisons=len(equiv),archived_baseline_comparisons=len(archive),
        engineering_equivalence=equiv,archived_baseline=archive,
        repeat_accuracy_identical=True,scene_split_disjoint=True,no_test_configuration_selection=True)
    dump(r/'audit.json',result)
    print(json.dumps({k:v for k,v in result.items() if not isinstance(v,list)},indent=2))


if __name__=='__main__':main()

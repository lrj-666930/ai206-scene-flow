from pathlib import Path
import json, csv, collections, h5py, numpy as np
root = Path('/root/autodl-tmp/fastnsf_adaptive/results')
read = lambda f: json.loads(f.read_text(encoding='utf-8-sig'))
pairs = read(root/'split.json')
held = read(Path('experiments/g3-heldout-av2-20261216/pairs.json'))
assert len(set(x['key'] for x in held)) == 15
assert not {x['scene'] for x in held} & {x['scene'] for x in pairs}
seen = {}
for x in pairs:
    with h5py.File(x['path']) as f:
        assert x['a'] in f and x['b'] in f
    for seed in (42069,42070):
        p = root/'runs'/f"{x['key']}_{seed}_trajectory"
        m = read(p/'metrics.json')
        assert m['scene']==x['scene'] and m['seed']==seed
        with (p/'trace.csv').open(encoding='utf-8-sig') as f:
            assert int(list(csv.DictReader(f))[-1]['step']) == m['steps'] == 500
        with np.load(p/'prediction.npz') as z:
            assert z.files
            for k in z.files:
                if z[k].dtype.kind=='f': assert np.isfinite(z[k]).all()
        seen[x['key'],seed] = x['split']
assert len(seen)==126
samples = read(root/'training_samples.json')
for s in samples:
    assert seen[s['key'],s['seed']]==s['split']
    assert len(s['features'])==19 and len(s['gains'])==3
    assert np.isfinite(s['features']+s['gains']).all()
print(collections.Counter(seen.values()),collections.Counter(s['split'] for s in samples))
print(sum(p.stat().st_size for p in (root/'dt_cache').glob('*')))

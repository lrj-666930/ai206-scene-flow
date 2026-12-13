"""Rebuild supervision at the actual decision horizons, then fit a fresh MLP."""
import argparse, csv, io, json, pickle, time, zipfile
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent


def reconstruct():
    samples = []
    with zipfile.ZipFile(HERE/'training_traces.zip') as z:
        for name in sorted(k for k in z.namelist() if k.endswith('/metadata.json')):
            base = name.rsplit('/', 1)[0] + '/'
            meta = json.loads(z.read(name))
            assert meta['split'] in ('train', 'val')
            trace = csv.DictReader(io.StringIO(z.read(base+'trace.csv').decode('utf-8-sig')))
            error = {int(r['step']): r['epe_dynamic'] for r in trace}
            for d in json.loads(z.read(base+'decisions.json')):
                step = d['step']
                future = [step+h for h in (20, 80, 160)]
                if d['epe_dynamic'] is None or future[-1] > meta['steps']:
                    continue
                if not all(error[s] for s in future):
                    continue
                gains = [float(d['epe_dynamic'])-float(error[s]) for s in future]
                samples.append(dict(key=meta['key'], scene=meta['scene'], split=meta['split'],
                                    seed=meta['seed'], step=step, features=d['features'],
                                    gains=gains, future_steps=future))
    return samples


def main():
    if not __debug__:
        raise RuntimeError('Do not use -O')
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', type=Path, default=HERE/'runtime/FastNSF')
    ap.add_argument('--out', type=Path, default=HERE/'runtime/refit')
    a = ap.parse_args()
    samples = reconstruct()
    assert samples == json.loads((a.pack/'source/training_samples.json').read_bytes())
    train, valid = [[s for s in samples if s['split'] == group] for group in ('train', 'val')]
    assert (len(train), len(valid)) == (582, 197)
    assert not {s['scene'] for s in train} & {s['scene'] for s in valid}
    X, y, Xv, yv = [np.array([s[k] for s in rows]) for rows in (train, valid)
                    for k in ('features', 'gains')]
    assert X.shape == (582, 19)
    ref = np.load(HERE/'E_mlp_validation.npz', allow_pickle=False)
    np.testing.assert_array_equal(yv, ref['target'])
    model = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16),
                          max_iter=600, early_stopping=False, alpha=.1, random_state=42069))
    start = time.perf_counter()
    model.fit(X, y)
    seconds = time.perf_counter()-start
    pred = model.predict(Xv)
    scores = {t: float(np.where(pred[:, -1] > t, yv[:, -1]-.03, 0).mean())
              for t in (.02, .05, .1, .2)}
    threshold = max(scores, key=scores.get)
    report = dict(train=len(X), validation=len(Xv), seed=42069, samples_match=True,
                  validation_mae=float(abs(pred-yv).mean()), training_seconds=seconds,
                  validation_utility=scores, threshold=threshold,
                  max_abs_diff=float(abs(ref['prediction']-pred).max()),
                  same_decisions=int(((pred[:, -1] > threshold) ==
                                      (ref['prediction'][:, -1] > .05)).sum()))
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out/'E_mlp.pkl').write_bytes(pickle.dumps(model))
    (a.out/'training_samples.json').write_text(json.dumps(samples, indent=2), encoding='utf8')
    (a.out/'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

"""Portable drivers for archived FastNSF measurements. No remote login."""
import argparse, hashlib, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent/'experiments'
MODES = dict(adaptive='adaptive-20261209', mlp='mlp-opt-20261210',
             coarse='coarse-fine-20261211', width64='mlp-width-20261212',
             width24='mlp-width24-20261212', budget='mlp-budget-20261212',
             threshold='mlp-threshold-20261213')
DRIVERS = dict(width64='run_width.py', width24='run_width.py',
               budget='run_budget.py', threshold='run_threshold.py')
RAW = '25e5c600-36fe-3245-9cc0-40ef91620c22.h5'


def read(f):
    return json.loads(f.read_bytes())


def write(f, value):
    f.write_text(json.dumps(value, indent=2), encoding='utf8')


def sha(f):
    with f.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def stage(mode, dst):
    src = EXP/('fastnsf-'+MODES[mode])
    dst.mkdir(parents=True)
    for f in src.rglob('*'):
        rel = f.relative_to(src)
        if not f.is_file() or 'artifacts' in rel.parts or '__pycache__' in rel.parts:
            continue
        if f.suffix not in {'.py', '.json', '.pkl', '.sh'}:
            continue
        # Some earlier GitHub uploads flattened the upstream subdirectory.
        target = dst/rel.as_posix().replace('upstream__', 'upstream/')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, target)
        if target.suffix == '.py':
            compile(target.read_bytes(), str(target), 'exec')
    main = dict(adaptive='adaptive.py', mlp='mlp_opt.py', coarse='experiment.py', **DRIVERS)
    for n in (main[mode], 'upstream/fastnsf.py', 'upstream/nsfp_module.py'):
        if not (dst/n).is_file():
            raise FileNotFoundError(dst/n)
    if mode == 'coarse':
        assert (dst/'models/M0.pkl').exists()
    if mode in DRIVERS or mode == 'coarse':
        assert (dst/'split_original.json').is_file()


def prepare_overlap(root, archive):
    shutil.copytree(HERE/'overlap', root)
    if archive is None:
        raise ValueError('overlap needs --zip /path/to/demo-data-v2.zip')
    dest = root/'data/source'/RAW
    dest.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z, z.open('demo/val/'+RAW) as inp, dest.open('wb') as out:
        shutil.copyfileobj(inp, out)
    if sha(dest) != '5491a6c2d7f6890ec50962c60d3cae4bded1a0c8b7505329ab61b8a92e39c947':
        raise ValueError('Raw H5 mismatch')


def rebuild(pack, rows):
    sys.path.insert(0, str(pack/'graph_controls/code'))
    import baseline_adaptive as base
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('NVIDIA GPU required')
    src = pack/'source'
    expected = read(HERE/'dt_tensor_sha256.json')
    files = {m['name']:m['sha256'] for m in read(pack/'dt_cache_manifest.json')}
    report = []
    for r in rows:
        key = r['key']
        path = src/'dt_cache'/(key+'.pt')
        reused = path.exists()
        c = base.load_pair(r)
        base.prepare_dt(c, src)
        arr = c['dt_ref'].detach().cpu().numpy()
        h = hashlib.sha256(arr.tobytes()).hexdigest()
        file_hash = sha(path)
        report.append(dict(key=key, reused=reused, tensor_sha256=h, file_sha256=file_hash,
                           same_tensor=h == expected[key], same_file=file_hash == files[path.name]))
        del arr, c
        write(src/'dt_audit.json', report)
        print(key, 'matching tensor:', report[-1]['same_tensor'], flush=True)
    print('Original tensors matched:', sum(r['same_tensor'] for r in report), '/', len(rows))


def main():
    if not __debug__:
        raise RuntimeError('Do not run with -O')
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['check', 'rebuild', 'overlap', *MODES])
    ap.add_argument('--pack', type=Path, default=HERE/'runtime/FastNSF')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--zip', type=Path)
    args = ap.parse_args()
    mode = args.mode
    pack = args.pack.resolve()
    data, src = pack/'data', pack/'source'
    root = (args.out or pack.parent/'history'/mode).resolve()
    code, out = root/'code', root/'results'
    os.environ.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
                      PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='0')
    os.environ['PATH'] = str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']

    def run(*parts):
        subprocess.run([sys.executable, '-B', '-u', *map(str, parts)], check=True)

    if mode == 'overlap':
        prepare_overlap(root, args.zip)
        for fn in ('run_overlap_study.py', 'controlled_overlap.py'):
            run(root/fn, '--root', root)
        return

    run(pack/'rerun_gpu.py', '--check-inputs')
    rows = read(pack/'graph_controls/code/split_original.json')
    assert len(rows) == 63 and {r['key'] for r in rows} == set(read(HERE/'dt_tensor_sha256.json'))
    for r in rows:
        r['path'] = str(data/(r['scene']+'.h5'))
    if mode == 'rebuild':
        rebuild(pack, rows)
        return
    root.mkdir(parents=True, exist_ok=False)
    if mode == 'check':
        for name in MODES:
            stage(name, code/name)
            if name in DRIVERS or name == 'coarse':
                split = read(code/name/'split_original.json')
                fields = ['scene','a','b','key','split']
                assert [[r[k] for k in fields] for r in split] == [[r[k] for k in fields] for r in rows]
        run(code/'coarse/experiment.py', '--stage', 'inspect', '--data', data,
            '--split', code/'coarse/split_original.json', '--out', out)
        if args.zip:
            prepare_overlap(root/'overlap', args.zip)
        print('CPU input and code checks passed. No GPU measurements.')
        return
    stage(mode, code)
    if mode == 'adaptive':
        out.mkdir()
        write(out/'split.json', rows)
        if (src/'dt_cache').is_dir():
            (out/'dt_cache').symlink_to(src/'dt_cache', target_is_directory=True)
        for step in ('pilot', 'trajectories', 'train', 'evaluate'):
            run(code/'adaptive.py', '--stage', step, '--data', data, '--out', out,
                '--cap', '500', '--seeds', '42069', '42070', *(['--sweep'] if step=='evaluate' else []))
        run(code/'verify.py', out)
    elif mode == 'mlp':
        write(src/'split.json', rows)
        for n in ('models.json', 'feature_schema.json'):
            shutil.copyfile(HERE/n, src/n)
        run(code/'mlp_opt.py', '--source', src, '--out', out, '--stage', 'all', '--repeats', '2')
    elif mode == 'coarse':
        os.environ['DT_CACHE_SOURCE'] = str(src/'dt_cache')
        subprocess.run(['bash', str(code/'run.sh'), str(data), str(out)], check=True)
    else:
        run(code/DRIVERS[mode], '--source', src, '--data', data, '--out', out)


if __name__ == '__main__':
    main()

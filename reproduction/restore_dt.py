"""Restore trusted, hash-pinned original PyTorch cache files without unpickling."""
import argparse, gzip, hashlib, json, shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('folder', type=Path, help='Directory with *.pt.gz or original *.pt')
ap.add_argument('--pack', type=Path, default=Path(__file__).resolve().parent/'runtime/FastNSF')
ap.add_argument('--check-only', action='store_true')
a = ap.parse_args()
dest = a.pack/'source/dt_cache'
rows = json.loads((a.pack/'dt_cache_manifest.json').read_bytes())
if not a.check_only:
    dest.mkdir(exist_ok=True, parents=True)
for i,r in enumerate(rows, 1):
    name = r['name']
    target = dest/name
    f = a.folder/name
    if not f.exists():
        f = a.folder/(name+'.gz')
    with (gzip.open(f,'rb') if f.suffix == '.gz' else f.open('rb')) as inp:
        if a.check_only or target.exists():
            h = hashlib.file_digest(inp,'sha256').hexdigest()
            if target.exists() and not a.check_only:
                with target.open('rb') as t:
                    if hashlib.file_digest(t,'sha256').hexdigest()!=r['sha256']:
                        raise ValueError(f'Different cache: {target}. Use a fresh --pack directory.')
        else:
            tmp = target.with_suffix('.pt.partial')
            with tmp.open('xb') as out:
                shutil.copyfileobj(inp,out,1024**2)
            with tmp.open('rb') as t:
                h = hashlib.file_digest(t,'sha256').hexdigest()
            if h == r['sha256']:
                tmp.rename(target)
        if h != r['sha256']:
            raise ValueError(name)
    print(i, '/', len(rows), name, 'OK', flush=True)

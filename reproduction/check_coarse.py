"""Reassemble coarse-to-fine audit inputs and invoke the original CPU evaluator."""
from pathlib import Path
import argparse, hashlib, json, zipfile, subprocess, sys

here = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('parts', type=Path)
ap.add_argument('--pack',type=Path, default=here/'runtime/FastNSF')
a = ap.parse_args()
if not __debug__:
    raise RuntimeError('Do not use -O')
with zipfile.ZipFile(here/'coarse_index.zip') as z:
    index = json.loads(z.read('index.json'))
groups = {}
for name, (digest, metrics) in index['runs'].items():
    groups.setdefault(digest, []).append((name, metrics))
assert len(groups) == 1052 and len(index['runs']) == 2068
archive = a.pack.parent/'coarse_audit.zip'
for name, digest in index['parts'].items():
    with (a.parts/name).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest() == digest, name
with zipfile.ZipFile(archive,'x') as out:
    out.writestr('package_manifest.json', json.dumps({'npz_count':2068}))
    for name in index['parts']:
        with zipfile.ZipFile(a.parts/name) as z:
            for key in z.namelist():
                data = z.read(key)
                for path, metrics in groups.pop(hashlib.sha256(data).hexdigest()):
                    out.writestr(path,data)
                    out.writestr(path.replace('prediction.npz','metrics.json'),json.dumps(metrics))
assert not groups
script = here.parent/'experiments/fastnsf-coarse-fine-20261211/audit_predictions.py'
subprocess.run([sys.executable,script,'--archive',archive,'--data',a.pack/'data',
                '--output',archive.with_suffix('.json')],check=True)

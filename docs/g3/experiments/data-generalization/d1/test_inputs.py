from pathlib import Path
import json,hashlib,zipfile
from collections import defaultdict
H=Path('repo/experiments/g3-heldout-av2-20261216')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(Path('masks.zip'))=='ad1aaaa1d501a91c0752e4c93d2ca8bbcf021863632e465a126a97f86a27eb95'
src=(H/'prepare_hold.py').read_text()
exec(src[src.index('def build_h5'):src.index('def eligible')])
rows=json.loads((H/'pairs.json').read_bytes())
Path('data').mkdir(exist_ok=True)
with zipfile.ZipFile('masks.zip') as z:
 for scene in sorted({x['scene'] for x in rows}):
  pairs=[(x['a'],x['b']) for x in rows if x['scene']==scene]
  assert pairs==list(map(tuple,json.loads((Path('test_raw')/scene/'pairs.json').read_bytes())))
  p=Path('data')/(scene+'.h5')
  if not p.exists():build_h5(scene,Path('test_raw'),p,pairs,z,{a:scene+'/'+a+'.feather' for a,b in pairs})
  print(p,sha(p),sha(p)==json.loads((H/'freeze.json').read_bytes())['files'][str(p)],flush=True)

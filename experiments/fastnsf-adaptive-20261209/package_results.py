from pathlib import Path
import zipfile,json,hashlib
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('/root/autodl-tmp/fastnsf_adaptive'));args=ap.parse_args();r=args.root
for name,predictions in [('summary.zip',False),('predictions.zip',True)]:
 with zipfile.ZipFile(r/name,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted((r/'results').rglob('*')):
   if not p.is_file() or 'dt_cache' in p.parts:continue
   if (p.name=='prediction.npz') != predictions:continue
   z.write(p,p.relative_to(r))
  if not predictions:
   for p in sorted((r/'code').rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(r))
   for p in [r/'experiment.log',r/'finish.log']:
    if p.exists():z.write(p,p.name)
 print(name,(r/name).stat().st_size,flush=True)
manifest={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [r/'summary.zip',r/'predictions.zip']}
(r/'bundle_manifest.json').write_text(json.dumps(manifest,indent=2))

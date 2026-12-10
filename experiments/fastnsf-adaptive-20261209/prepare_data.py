"""Select raw frame pairs before any experiment outcomes; preserve point order."""
import h5py,numpy as np,json,zipfile
from pathlib import Path
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--runtime-data',type=Path,required=True);args=ap.parse_args()
r=args.root;out=r/'subset';out.mkdir(exist_ok=True)
rows=[];inventory=[]
for path in sorted(r.glob('*.h5')):
 scene=path.stem
 split='test' if scene.startswith('25e5') else 'val' if scene.startswith('3b35') else 'train'
 with h5py.File(path) as h:
  keys=sorted(h,key=int);pairs=[(k,keys[i+1]) for i,k in enumerate(keys[:-1]) if 'flow' in h[k] and (split=='train' or ('eval_mask' in h[k] and h[k]['eval_mask'][:].any()))]
  n={'train':12,'val':8,'test':31}[split]
  chosen=list(range(len(pairs))) if split=='test' else sorted(set(np.linspace(0,len(pairs)-1,min(n,len(pairs))).round().astype(int)))
  needed=set()
  for j in chosen:
   a,b=pairs[j];needed|={a,b};rows.append(dict(scene=scene,split=split,a=a,b=b,key=f'{scene[:8]}_{a}',path=str(args.runtime_data/f'{scene}.h5')))
  inventory.append(dict(scene=scene,split=split,original_frames=len(keys),eligible_pairs=len(pairs),selected_pairs=len(chosen),copied_frames=len(needed),original_bytes=path.stat().st_size,fields=list(h[keys[0]])))
  with h5py.File(out/path.name,'w') as dest:
   for k in sorted(needed):
    g=dest.create_group(k)
    for field in ['lidar','ground_mask','flow','flow_is_valid','eval_mask','flow_instance_id','ego_motion']:
     if field in h[k]:g.create_dataset(field,data=h[k][field][:],compression='gzip',compression_opts=1)
 print(scene,split,len(chosen),(out/path.name).stat().st_size,flush=True)
(out/'split.json').write_text(json.dumps(rows,indent=2));(out/'inventory.json').write_text(json.dumps(inventory,indent=2))
with zipfile.ZipFile(r/'subset.zip','w',compression=zipfile.ZIP_STORED) as z:
 for p in out.iterdir():z.write(p,p.name)
print('Bundle', (r/'subset.zip').stat().st_size,flush=True)

from extract import *
from collections import defaultdict
from dataprocess.extract_av2 import read_pose_pc_ground,compute_sceneflow,ArgoverseStaticMap
import h5py,adaptive,pandas as pd
def prepare(prefix):
 d,=Path('raw').glob(prefix+'*')
 s=d.name
 assert s[:8] in ids.values()
 assert s not in {x['scene'] for x in json.loads(Path('repo/experiments/g3-heldout-av2-20261216/pairs.json').read_text())}
 pairs=json.loads((d/'all.json').read_text())
 assert len(pairs)>=12
 stamps={int(t) for p in pairs for t in p}
 for file in ['annotations','city_SE3_egovehicle']:
  table=pd.read_feather(d/(file+'.feather'))
  assert stamps<=set(table.timestamp_ns)
 path=d/'all.h5'
 if not path.exists():
  m=ArgoverseStaticMap.from_map_dir(d/'map',build_raster=True)
  inst=defaultdict(lambda:len(inst))
  with h5py.File(d/'all.tmp.h5','w') as f:
   for t in sorted(stamps):
    pc,_,_,pose,g=read_pose_pc_ground(d.parent,s,t,m)
    h=f.create_group(str(t))
    for k,v in dict(lidar=pc.astype('f4'),ground_mask=g.astype(bool),pose=pose.transform_matrix).items():h[k]=v
   for a,b in pairs:
    r=compute_sceneflow(d.parent,s,(int(a),int(b)),inst)
    for k,v in dict(flow=r['flow_0_1'].astype('f4'),flow_is_valid=r['valid_0'].astype(bool),flow_instance_id=r['instances'].astype('i2'),ego_motion=r['ego_motion'].transform_matrix.astype('f4')).items():f[a][k]=v
  (d/'all.tmp.h5').rename(path)
 rows=[]
 with h5py.File(path) as f:
  for a,b in pairs:
   row=dict(a=a,b=b,scene=s,split='train',key=prefix+'_'+a,path=str(path.resolve()))
   c=adaptive.load_pair(row)
   assert len(c['q']) and len(c['p']) and np.isfinite(c['gt']).all()
   dyn=c['dynamic']&c['score']
   row.update(scored=int(c['score'].sum()),dynamic=int(dyn.sum()),valid_ratio=float(f[a]['flow_is_valid'][:].mean()),mean_dynamic_m=float(np.linalg.norm(c['gt'][dyn],axis=1).mean()) if dyn.any() else None)
   print(row,flush=True)
   assert row['scored']>0
   rows.append(row)
 save(d/'quality.json',json.dumps(rows,allow_nan=False).encode())
 valid=[x for x in rows if x['dynamic']>0]
 print('valid',len(valid),flush=True)
 assert len(valid)>=12
 rows=[valid[j] for j in np.linspace(0,len(valid)-1,12).round().astype(int)]
 save(d/'verified.json',json.dumps(rows,allow_nan=False).encode())
for prefix in sys.argv[1:]:prepare(prefix)

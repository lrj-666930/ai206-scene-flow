"""Independently validate every exported flow and recompute its GT EPE on CPU."""
import hashlib,io,json,zipfile
from pathlib import Path
import numpy as np
import h5py

import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--archive',type=Path,required=True)
parser.add_argument('--data',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--expected-sha256')
args=parser.parse_args()
DATA=args.data
archive=args.archive
h=hashlib.sha256()
with archive.open('rb') as f:
    for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
if args.expected_sha256:
    assert h.hexdigest()==args.expected_sha256,'Archive hash mismatch'
cache={}
max_difference=0.
count=0
stages={}
with zipfile.ZipFile(archive) as z:
    manifest=json.loads(z.read('package_manifest.json'))
    names=z.namelist()
    assert len(names)==len(set(names)),'Duplicate archive members'
    for name in names:
        if not name.endswith('/prediction.npz'):continue
        metric=name.rsplit('/',1)[0]+'/metrics.json'
        row=json.loads(z.read(metric))
        with np.load(io.BytesIO(z.read(name))) as p:
            flow=p['residual_flow'];indices=p['source_indices'];best=int(p['best_step'])
        assert flow.shape==(len(indices),3),name
        assert np.isfinite(flow).all(),name
        assert (np.diff(indices)>0).all(),name
        assert best==row['best_step'] and 1<=best<=row['steps'],name
        if row['key'] not in cache:
            stamp=row['key'].split('_',1)[1]
            with h5py.File(DATA/(row['scene']+'.h5')) as source:
                s=source[stamp]
                x=s['lidar'][:,:3].astype('float32')
                gt=s['flow'][:,:3].astype('float32')
                ego=s['ego_motion'][:].astype('float32')
                ground=s['ground_mask'][:].ravel().astype(bool)
                valid=s['flow_is_valid'][:].ravel().astype(bool)
                if 'eval_mask' in s:valid &= s['eval_mask'][:].ravel().astype(bool)
            source_mask=(~ground)&np.isfinite(x).all(1)&((x>=[-51.2,-51.2,-3])&(x<=[51.2,51.2,3])).all(1)
            expected=np.flatnonzero(source_mask)
            assert np.array_equal(indices,expected),name
            aligned=x[indices]@ego[:3,:3].T+ego[:3,3]
            residual=gt[indices]-(aligned-x[indices])
            score=valid[indices]&np.isfinite(gt[indices]).all(1)&(np.linalg.norm(x[indices,:2],axis=1)<=35)
            dynamic=np.linalg.norm(residual,axis=1)>=.05
            cache[row['key']]=(expected,residual,score,dynamic)
        expected,gt,score,dynamic=cache[row['key']]
        assert np.array_equal(indices,expected),name
        assert int(score.sum())==row['points'],name
        assert int((score&dynamic).sum())==row['dynamic_points'],name
        error=np.linalg.norm(flow-gt,axis=1)
        for target,mask in [('all',score),('dynamic',score&dynamic),('static',score&~dynamic)]:
            actual=float(error[mask].mean()) if mask.any() else None
            recorded=row['epe_'+target]
            if actual is None:assert recorded is None,name
            else:
                delta=abs(actual-recorded);max_difference=max(max_difference,delta)
                assert delta<=1e-5,(name,target,delta)
        count+=1
        stage=name.split('/')[1]
        stages[stage]=stages.get(stage,0)+1
        if count%250==0:print('AUDITED_PREDICTIONS',count,flush=True)
assert count==manifest['npz_count'],(count,manifest['npz_count'])
result=dict(status='passed',predictions=count,stages=stages,frame_pairs=len(cache),
    source_indices_full_cloud=True,all_flows_finite=True,
    exported_best_steps_match=True,all_GT_metrics_recomputed=True,
    max_EPE_cpu_gpu_difference_m=max_difference,tolerance_m=1e-5,
    audited_archive_sha256=h.hexdigest())
args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2),flush=True)

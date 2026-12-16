"""Portable offline check. No remote environment, CUDA or model deserialization."""
from pathlib import Path

import io, hashlib, csv, json, zipfile, argparse, re
import h5py,numpy as np
base=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def truth(p,row):
    with h5py.File(p/(row['scene']+'.h5')) as h:
        a=h[row['a']]
        assert row['b'] in h
        x=a['lidar'][:,:3].astype('float32')
        gt=a['flow'][:,:3].astype('float32')
        eg=a['ego_motion'][:].astype('float32')
        ground=a['ground_mask'][:].ravel().astype(bool)
        valid=a['flow_is_valid'][:].ravel().astype(bool)
        if 'eval_mask' in a:valid &= a['eval_mask'][:].ravel().astype(bool)
    inside=np.isfinite(x).all(1)&((x>=[-51.2,-51.2,-3])&(x<=[51.2,51.2,3])).all(1)
    idx=np.flatnonzero(inside&~ground)
    transform=x[idx]@eg[:3,:3].T+eg[:3,3]
    residual=gt[idx]-(transform-x[idx])
    score=valid[idx]&np.isfinite(gt[idx]).all(1)&(np.linalg.norm(x[idx,:2],axis=1)<=35)
    dyn=np.linalg.norm(residual,axis=1)>=.05
    return idx,residual,[score,score&dyn,score&~dyn]

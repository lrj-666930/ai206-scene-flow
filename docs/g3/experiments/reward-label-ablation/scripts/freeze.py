"""Select by time and GT availability only, before fitting or calibration."""
from pathlib import Path
from collections import defaultdict
import zipfile,random,json,numpy as np,os,re,h5py,hashlib
D=Path('../g3-d1-v1')
H=D/'repo/experiments/g3-heldout-av2-20261216'
source=(H/'prepare_hold.py').read_text()
exec(source[source.index('def build_h5'):source.index('def eligible')])
tar=Path('/root/autodl-pub/argoverse2.0-sensor')
files=sorted(tar.glob('val-*.tar'))
starts=[re.search(rb'sensor/val/([a-f0-9-]{36})',f.open('rb').read(4096))[1].decode() for f in files]
print(starts)
assert starts==sorted(starts)
def choose(ts):
    possible=[(str(x),str(y)) for x,y in zip(ts,ts[1:]) if str(x) in names]
    assert len(possible)>=n
    return [dict(scene=target,a=x,b=y) for x,y in possible]
src=(D/'held.py').read_text().split('import re')[0]
exec(src.replace('for x in rows:', 'for x in choose(ts):'))
read=lambda p:json.loads(p.read_bytes())
exclude=set(Path('exclude.txt').read_text().split())
old=[r for r in read(Path('../fastnsf_adaptive/results/split.json')) if r['split']=='val']
reg=read(H/'pairs.json')
for r in reg:
    r.update(split='regression',path=str((D/'data'/(r['scene']+'.h5')).resolve()))
manifest=old+reg
Path('data').mkdir(exist_ok=True)
with zipfile.ZipFile(D/'masks.zip') as z:
    scenes=sorted({s.split('/')[0] for s in z.namelist() if s.endswith('.feather')}-exclude)
    random.Random(42069).shuffle(scenes)
    accepted=0
    for target in scenes:
        if accepted==14: break
        n=8 if accepted<4 else 5
        names={Path(f).stem:f for f in z.namelist() if f.startswith(target+'/') and f.endswith('.feather')}
        folder=Path('test_raw')/target
        if not (folder/'pairs.json').exists():
            scan(max(f for k,f in zip(starts,files) if k<=target))
        pairs=read(folder/'pairs.json')
        path=Path('data')/(target+'.h5')
        if not path.exists(): build_h5(target,Path('test_raw'),path,pairs,z,names)
        good=[]
        with h5py.File(path) as h:
            for a,b in pairs:
                g=h[a]
                x=g['lidar'][:,:3]
                e=g['ego_motion'][:]
                gt=g['flow'][:]
                m=g['eval_mask'][:].ravel().astype(bool)&g['flow_is_valid'][:].ravel().astype(bool)&~g['ground_mask'][:].ravel().astype(bool)&(np.linalg.norm(x[:,:2],axis=1)<=35)&(abs(x[:,2])<=3)&np.isfinite(gt).all(1)
                fg=g['flow_category_indices'][:].ravel()>0
                d=np.linalg.norm(gt-(x@e[:3,:3].T+e[:3,3]-x),axis=1)>=.05
                counts=[int((m&k).sum()) for k in (fg&d,fg&~d,~fg&~d)]
                if min(counts)>0:
                    good.append(dict(scene=target,a=a,b=b,key=target[:8]+'_'+a,path=str(path.resolve()),split='val' if n==8 else 'fresh',counts=counts))
        print(target,len(good),n,flush=True)
        if len(good)<n: continue
        manifest.extend(good[i] for i in np.linspace(0,len(good)-1,n).round().astype(int))
        accepted+=1
assert len(manifest)==105 and len({r['key'] for r in manifest})==105
assert len({r['scene'] for r in manifest})==18
assert not {r['scene'] for r in manifest}&{r['scene'] for r in read(D/'combined.json') if r['split']=='train'}
save(Path('manifest.json'),json.dumps(manifest,indent=2).encode())
print('FROZEN',hashlib.sha256(Path('manifest.json').read_bytes()).hexdigest())

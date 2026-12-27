"""Work in an empty sibling of the frozen D1 and reward experiments."""
import json,zipfile,random,hashlib,csv,os,re,h5py,numpy as np
from collections import defaultdict
from pathlib import Path
D=Path('../g3-d1-v1')
H=D/'repo/experiments/g3-heldout-av2-20261216'
R=Path('../g3-reward-v1')
read=lambda p:json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
Mdir=Path('manifests')
Mdir.mkdir(exist_ok=True)
def write(name,items):
    import io
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(items[0]))
    w.writeheader();w.writerows(items)
    save(Mdir/(name+'.csv'),buf.getvalue().encode())

def select(ts):
    if target==main[0]['scene']:return main
    valid=[(str(a),str(b)) for a,b in zip(ts,ts[1:]) if str(a) in names]
    assert len(valid)>=10
    return [dict(scene=target,a=valid[i][0],b=valid[i][1]) for i in np.linspace(0,len(valid)-1,10).round().astype(int)]

if __name__=='__main__':
    src=(D/'held.py').read_text().split('import re')[0]
    exec(src.replace('for x in rows:', 'for x in select(ts):'))
    src=(H/'prepare_hold.py').read_text()
    exec(src[src.index('def build_h5'):src.index('def eligible')])
    old=read(Path('../fastnsf_adaptive/results/split.json'))
    main=[x for x in old if x['split']=='test']
    held=read(H/'pairs.json')
    assert len(main)==31 and len(held)==15
    loss=Path('../loss1220')
    excluded=defaultdict(set)
    for name,items in [('original',old),('reward',read(R/'manifest.json')),('D1',read(D/'combined.json')),('loss',read(loss/'pairs.json')+read(loss/'code/split_original.json'))]:
        for item in items:excluded[item['scene']].add(name)
    for s in (R/'exclude.txt').read_text().split():excluded[s].add('prior')
    for p in loss.rglob('*.csv'):
        if p.stat().st_size<100000000:
            for uid in set(re.findall(rb'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',p.read_bytes())):excluded[uid.decode()].add('loss')
    write('excluded_scenes',[dict(scene=s,reason='+'.join(sorted(v))) for s,v in sorted(excluded.items())])
    files=sorted(Path('/root/autodl-pub/argoverse2.0-sensor').glob('val-*.tar'))
    starts=[re.search(rb'sensor/val/([a-f0-9-]{36})',f.open('rb').read(4096))[1].decode() for f in files]
    assert starts==sorted(starts)
    def city(d):return next((d/'map').glob('*ground_height*')).stem.split('____')[-1]
    def make(s,a,b,group,c,path,i):
        return dict(scene=s,key=s[:8]+'_'+a,a=a,b=b,split=group,city=c,path=str(path),seeds='42069|42070',dense=int(i==0))
    groups=defaultdict(list)
    for i,row in enumerate(held):
        s=row['scene']
        p=D/'data'/(s+'.h5')
        assert sha(p)==read(H/'freeze.json')['files']['data/'+p.name]
        groups['heldout'].append(make(s,row['a'],row['b'],'heldout',city(D/'test_raw'/s),p,sum(r['scene']==s for r in held[:i])))
    Path('data').mkdir(exist_ok=True)
    with zipfile.ZipFile(D/'masks.zip') as z:
        pool=sorted({s.split('/')[0] for s in z.namelist() if s.endswith('.feather')}-set(excluded))
        random.Random(20261220).shuffle(pool)
        assert len(pool)>=40
        write('future_test_manifest',[dict(scene=s,source='AV2 Sensor val',planned_pairs=10,seeds='42069|42070',status='scene_only') for s in pool[:20]])
        for target in [main[0]['scene']]+pool[20:40]:
            folder=Path('test_raw')/target
            names={Path(f).stem:f for f in z.namelist() if f.startswith(target+'/') and f.endswith('.feather')}
            if not (folder/'pairs.json').exists():scan(max(f for k,f in zip(starts,files) if k<=target))
            pairs=read(folder/'pairs.json')
            path=Path('data')/(target+'.h5')
            if not path.exists():build_h5(target,Path('test_raw'),path,pairs,z,names)
            group='main' if target==main[0]['scene'] else 'development'
            with h5py.File(path) as f:
                for i,(a,b) in enumerate(pairs):
                    g=f[a]
                    x=g['lidar'][:,:3]
                    ok=g['eval_mask'][:].ravel().astype(bool)&g['flow_is_valid'][:].ravel().astype(bool)&~g['ground_mask'][:].ravel().astype(bool)&(np.linalg.norm(x[:,:2],axis=1)<=35)&(abs(x[:,2])<=3)&np.isfinite(g['flow'][:]).all(1)
                    assert ok.any() and 90000000<int(b)-int(a)<110000000
                    if group=='main':
                        with h5py.File(main[i]['path']) as orig:
                            for k in ['lidar','flow','ground_mask','ego_motion','flow_is_valid','eval_mask']:
                                np.testing.assert_allclose(g[k][:].ravel(),orig[a][k][:].ravel(),atol=1e-5)
                        path=Path(main[i]['path'])
                    groups[group].append(make(target,a,b,group,city(folder),path,i))
            print(group,target,city(folder),flush=True)
    for group,n,fn in [('main',31,'historical_main'),('heldout',15,'historical_heldout'),('development',200,'oracle_development')]:
        assert len(groups[group])==n
        write(fn+'_manifest',groups[group])
    rows=sum(groups.values(),[])
    assert len({x['key'] for x in rows})==246 and len({x['scene'] for x in rows}|set(pool[:20]))==44
    save(Mdir/'split_audit.json',json.dumps(dict(seed=20261220,pool=len(pool),cities=sorted({x['city'] for x in groups['development']}),intersections=0,hashes={p.name:sha(p) for p in Mdir.glob('*.csv')},sensitivity='first pair by time per scene, both seeds',cases='rank development scenes by B-D relative gain; min, lower median, max; nearest median-gain frame with dynamic objects, seed 42069'),indent=2).encode())
    print('FROZEN')

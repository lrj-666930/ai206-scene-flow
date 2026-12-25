"""Independent table checks. Does not load a model or access future test scenes."""
from pathlib import Path
import json,hashlib,itertools
import pandas as pd,numpy as np
M=Path('manifests')
T=Path('tables')
def load(p):return pd.read_csv(p)
audit=json.loads((M/'split_audit.json').read_text())
for f,d in audit['hashes'].items():
    assert hashlib.sha256((M/f).read_bytes()).hexdigest()==d,f
files=['historical_main','historical_heldout','oracle_development','future_test']
groups=[load(M/(n+'_manifest.csv')) for n in files]
assert [len(g) for g in groups]==[31,15,200,20]
assert [g.scene.nunique() for g in groups]==[1,3,20,20]
assert not any(set(a.scene)&set(b.scene) for a,b in itertools.combinations(groups,2))
excluded=set(load(M/'excluded_scenes.csv').scene)
assert not (set(groups[2].scene)|set(groups[3].scene))&excluded
manifest=pd.concat(groups[:3])
assert manifest.key.nunique()==246
assert ((manifest.b-manifest.a).between(90000000,110000000)).all()
a=load(T/'audit.csv')
assert set(zip(a.key,a.seed))==set(itertools.product(manifest.key,[42069,42070])) and len(a)==492
assert a.checked.sum()==6 and a.archive_match.dropna().sum()==92
assert a.groupby('key').dtsha.nunique().max()==1
r=load(T/'runs.csv')
assert r.variant.value_counts().to_dict()=={'best20':492,'instant20':492,'best10':48,'best50':48}
assert (np.diff(r[list('ABCDE')],axis=1)<=1e-10).all()
main=r[r.variant=='best20'].set_index(['key','seed'])
cur=load(T/'curves.csv')
best=cur[cur.region=='all'].groupby(['key','seed']).epe.min()
np.testing.assert_allclose(main.B.sort_index(),best.sort_index(),atol=1e-10)
obj=load(T/'objects.csv')
np.testing.assert_array_equal(obj.groupby(['key','seed']).points.sum().reindex(main.index,fill_value=0),main.nd)
for k in ['C','D']:
    total=(obj[k]*obj.points).groupby([obj.key,obj.seed]).sum().reindex(main.index,fill_value=0)
    static=cur[cur.region=='static'].groupby(['key','seed']).epe.min().reindex(main.index,fill_value=0)
    np.testing.assert_allclose(main[k],(total+static*(main.n-main.nd))/main.n,atol=1e-10)
assert (main.loc[main.nd==0,'t_dyn'].isna()).all()
for name,frame in [('52','315966107460266000'),('81','315966113460081000')]:
    v=obj[(obj.instance==int(name))&(obj.key=='25e5c600_'+frame)]
    assert len(v)==2 and (v.points=={'52':630,'81':753}[name]).all()
print('PASS: split, coverage, archive, DT, nesting, per-region reconstructions and vehicle masks')

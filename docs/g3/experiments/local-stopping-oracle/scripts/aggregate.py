"""Verify point predictions, aggregate official buckets and retain group curves."""
from run import *
import pandas as pd
from collections import defaultdict
from types import SimpleNamespace
out=Path('tables')
out.mkdir(exist_ok=True)
def gains(row):
    for name,u,v in [('global','A','B'),('dynamic_static','B','C'),('object','C','D'),('local','B','D'),('point','D','E')]:
        d=row[u]-row[v]
        row[name+'_m']=d
        row[name+'_mm']=d*1000
        row[name+'_pct']=100*d/row[u] if row[u] else np.nan
    return row
def buckets(rows):
    obj=OfficialMetrics()
    for b in rows:
        for x in b:
            obj.bucketedMatrix.accumulate_value(x['name'],tuple(map(float,x['thresholds_range'])),x['avg_epe'],x['avg_range'],x['count'])
    return obj.bucketedMatrix.get_mean_average_values(normalized=True).dynamic_error

def aggregate(partial):
    paths=sorted(Path('runs').glob('*/*/result.json'))
    if not partial:assert len(paths)==492
    allrows=[]; scores=[]; objects=[]; curves=[]; audit=[];vectors=[]
    bs={}
    for path in paths:
        r=read(path)
        key,seed=r['key'],r['seed']
        meta={k:r[k] for k in ['split','scene','city','key','seed']}
        folder=path.parent
        assert sha(folder/'pred.npz')==r['pred_hash']
        c=base.load_pair(r)
        m=c['score']
        gt=c['gt'][m]
        mat=r['details']['best20']
        with np.load(folder/'pred.npz') as data:
            np.testing.assert_array_equal(c['indices'][m],data['idx'])
            for name in 'ABCDE':
                value=np.linalg.norm(data[name].astype(float)-gt,axis=1).mean()
                assert abs(value-mat['scores'][name]['overall'])<1e-9
            ref=None
            if r['split']=='heldout':
                ref=Path('../g3-reward-v1/test')/key/str(seed)/'G3_frozen.json'
                z=read(ref)
                with np.load(ref.parent/(z['flow']+'.npz')) as prev:prior=prev['p'][m]
            if r['split']=='main':
                ref=Path('../fastnsf_graph_controls_20261213/results/runs')/f'{key}_{seed}_G3_r0/prediction.npz'
                with np.load(ref) as prev:prior=prev['residual_flow'][m]
            match=np.array_equal(prior,data['A']) if ref else None
            points=len(gt)
            assert len(data['tE'])==points
        audit.append(dict(**meta,**{k:r[k] for k in ['stop','export','trace_s','verify_s','checked','score_s','peak_mib','disk_delta','dt_bytes','dtsha','pred_hash']},archive_match=match,bytes=sum(p.stat().st_size for p in folder.iterdir())))
        for variant,item in r['details'].items():
            data=item['scores']
            v=[data[k]['overall'] for k in 'ABCDE']
            assert np.max(np.diff(v))<1e-10
            row=dict(**meta,variant=variant,**dict(zip('ABCDE',v)),**item['info'],stop=r['stop'],export=r['export'],motion=r['motion'],maximum=r['max_motion'],dt_mean=r['dt_mean'],dt10=r['dt_q'][0],dt50=r['dt_q'][1],dt90=r['dt_q'][2])
            row['fraction']=row['nd']/row['n']
            row['gap']=row['t_dyn']-row['t_static'] if row['t_dyn'] and row['t_static'] else None
            row['abs_gap']=abs(row['gap']) if row['gap'] is not None else None
            allrows.append(gains(row))
        for name,stats in mat['scores'].items():
            scores.append(dict(**meta,method=name,**stats))
            bs[key,seed,name]=r['buckets'][name]
        for obj in r['objects_data']:
            objects.append(dict(**meta,**{k:v for k,v in obj.items() if k not in ['xy','flow','gt']}))
        for j,t in enumerate(r['times']):
            for k,y in r['curves'].items():
                curves.append(dict(key=key,seed=seed,t=t,export=r['export_map'][str(t)],region=k,epe=y[j]))
            for o in r['objects_data']:
                vectors.append(dict(key=key,seed=seed,t=t,instance=o['instance'],x=o['xy'][0],y=o['xy'][1],gx=o['gt'][0],gy=o['gt'][1],px=o['flow'][j][0],py=o['flow'][j][1]))
    def save(name,rows):pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,na_rep='NA')
    for name,items in [('audit',audit),('runs',allrows),('metrics',scores),('objects',objects),('curves',curves),('vectors',vectors)]:save(name,items)
    f=pd.DataFrame(allrows)
    ss=pd.DataFrame(scores)
    if not partial:
        assert f.groupby('variant').size().to_dict()=={'best10':48,'best20':492,'instant20':492,'best50':48}
        assert all(len(x)==2 and x.dtsha.nunique()==1 for _,x in pd.DataFrame(audit).groupby('key'))
    fields=list('ABCDE')+['n','nd','fraction','objects','motion','maximum','dt_mean','dt10','dt50','dt90','t_dyn','t_static','gap','abs_gap','span','sd','overlap1','overlap5','iou1','iou5','distinct','stop','export','t_B']
    pairs=f.groupby(['variant','split','scene','city','key'])[fields].mean().reset_index()
    scenes=pairs.groupby(['variant','split','scene','city'])[fields].mean().reset_index()
    scenes['maximum']=f.groupby(['variant','split','scene','city']).maximum.max().values
    main=scenes[scenes.variant=='best20'].copy()
    save('pairs',pairs.apply(gains,axis=1))
    save('scenes',main.apply(gains,axis=1))
    save('supplement',scenes.apply(gains,axis=1))
    save('groups',main.groupby('split')[list('ABCDE')].mean().reset_index().apply(gains,axis=1))
    sums=[]
    for by in ['split','scene']:
        for (label,method),g in ss.groupby([by,'method']):
            row=dict(scope=by,label=label,method=method,n=len(g))
            for k in ['overall','dynamic','static','FD','FS','BS','three','bnepe']:
                row[k+'_valid']=g[k].count()
                if k!='bnepe':
                    row[k]=g.groupby(['scene','key'])[k].mean().groupby('scene').mean().mean()
                    row[k+'_flat']=g[k].mean()
            row['bnepe']=buckets([bs[x.key,x.seed,method] for x in g.itertuples()])
            row['three_class_mean']=np.mean([row[k] for k in ['FD','FS','BS']])
            sums.append(row)
    save('accuracy',sums)
    print('AGG_OK',len(paths))
if __name__=='__main__':aggregate('partial' in sys.argv)

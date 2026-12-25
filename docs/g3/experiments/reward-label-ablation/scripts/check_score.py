from analyze import *
from online import inputs, score, base
r=read(Path('manifest.json'))[8]
r['path']=str((D/'data'/(r['scene']+'.h5')).resolve())
c,aux,file=inputs(r)
with h5py.File(r['path']) as h:
    for folder in (D/'results/runs').glob(r['key']+'*'):
        with np.load(folder/'prediction.npz') as z:
            p=z['residual_flow']
            np.testing.assert_array_equal(c['indices'],z['source_indices'])
        met=score(p,c,aux)
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/(met['flow']+'.npz')
            np.savez_compressed(path,p=p,idx=c['indices'])
            e,b=official(h,r,path)
            for k in ['fd','fs','bs']:assert abs(met[k]-e['EPE_'+k.upper()])<1e-6,(met,e)
            obj=OfficialMetrics()
            obj.step(e,b)
            obj.normalize()
            print(folder.name,met['tw'],obj.epe_3way['Three-way'])

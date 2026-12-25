"""Online test. Reuse only identical (weights, threshold) across A/B/C."""
from online import *
import csv
from collections import defaultdict

def policies():
    tasks=defaultdict(list)
    for row in csv.DictReader(open('tables/thresholds.csv')):
        tasks[row['name'],float(row['threshold'])].append(row['mode'])
    assert sum(map(len,tasks.values()))==108
    for name in ['A_CG','B500_CG','G3','D1-42069','D1-42070','D1-42071']:
        tasks[name,.05]=['frozen']
    result=[]
    for (name,t),modes in tasks.items():
        model=None
        if not name.endswith('_CG'):
            if name=='G3':
                f=O/'E_mlp.pkl'
                expected=read(D/'repo/experiments/g3-heldout-av2-20261216/freeze.json')['weight']
            elif '-R' in name:
                f=Path('models')/(name+'.pkl')
                expected=read(f.with_suffix('.json'))['sha256']
            else:
                f=D/(name+'.pkl')
                expected=read(D/'results'/('fit-'+name.split('-')[-1]+'.json'))['sha256']
            assert sha(f)==expected
            model=pickle.loads(f.read_bytes())
            model.predict(np.zeros((1,19)))
        result.append((name,t,''.join(modes),model,runner(t)))
    return result

def bench(row,tasks):
    folder=Path('test')/row['key']
    if (folder/'verified.json').exists():return
    c,aux,file=inputs(row)
    dt=sha(file)
    for seed in SEEDS:
        root=folder/str(seed)
        root.mkdir(exist_ok=True,parents=True)
        if not (root/'path.json').exists():
            path=full(c,seed,aux)
            dump(root/'path.json',dict(dt=dt,path=path))
        ref=read(root/'path.json')
        assert ref['dt']==dt
        path=ref['path']
        order=list(tasks)
        random.Random(int(row['a'])+seed).shuffle(order)
        for name,t,mode,clf,execute in order:
            fp=root/f'{name}_{mode}.json'
            if not fp.exists():
                if clf is None:
                    p,m,ds,_=one(c,name,seed,None)
                else:
                    p,m,ds,_=execute(c,'G3',seed,clf)
                    d=replay(path,clf,t)
                    assert (m['steps'],m['best_step'],digest(p))==(d['t'],d['best'],d['flow']),(name,t,m,d)
                met=score(p,c,aux)
                assert np.isfinite(p).all() and met['tw'] is not None
                pred=root/(met['flow']+'.npz')
                if not pred.exists():
                    np.savez_compressed(root/'partial.npz',p=p,idx=c['indices'])
                    (root/'partial.npz').rename(pred)
                actions=[x for x in ds if x['action']!='committed_continue']
                count=sum(x['action']=='continue' for x in actions)
                dump(fp,dict(key=row['key'],scene=row['scene'],split=row['split'],seed=seed,name=name,mode=mode,threshold=t,seconds=m['total_seconds'],steps=m['steps'],best=m['best_step'],count=count,dt=dt,actions=actions,**met))
            rec=read(fp)
            assert rec['threshold']==t and rec['dt']==dt
            with np.load(root/(rec['flow']+'.npz')) as z:
                assert digest(z['p'])==rec['flow'] and np.array_equal(z['idx'],c['indices'])
        print('DONE',row['key'],seed,len(tasks),time.time(),flush=True)
    dump(folder/'verified.json',dict(dt=dt,n=2*len(tasks)))
    finish(file)

if __name__=='__main__':
    tasks=policies()
    freeze=dict(manifest=sha(Path('manifest.json')),thresholds=sha(Path('tables/thresholds.csv')),models=sha(Path('tables/models.csv')),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,tasks=len(tasks),source=sha(Path(accelerated.__file__)))
    print(freeze)
    if Path('frozen.json').exists():assert read('frozen.json')==freeze
    else:dump(Path('frozen.json'),freeze)
    for split in ('regression','fresh'):
        for row in read('manifest.json'):
            if row['split']==split: bench(row,tasks)
        print(split,'COMPLETE')

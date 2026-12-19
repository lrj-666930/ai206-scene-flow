from fit import *
def calibrate():
    paths=[]
    for r in read(Path('manifest.json')):
        if r['split']!='val':continue
        root=Path('validation')/r['key']
        assert len(read(root/'verified.json'))==6
        paths.extend(read(root/f'{s}.json') for s in seeds[:2])
    assert len(paths)==80
    assert all(all(x['tw'] is not None for x in path) for path in paths)
    trials=[]; choices=[]
    for size in ['Original','D1']:
        for s in seeds:
            for j in range(6):
                name=f'{size}-R{j}-{s}'
                p=Path('models')/(name+'.pkl')
                m=read(p.with_suffix('.json'))
                assert sha(p.read_bytes())==m['sha256']
                clf=pickle.loads(p.read_bytes())
                preds=[[clf.predict(np.asarray([x['x']]))[0,-1] if x['t']<500 else -np.inf for x in path] for path in paths]
                trial=[]
                for t in m['candidates']:
                    exports=[path[next(i for i,u in enumerate(pred) if u<=t)] for path,pred in zip(paths,preds)]
                    trial.append(dict(name=name,threshold=t,steps=np.mean([d['t'] for d in exports]),tw=np.mean([d['tw'] for d in exports])))
                trials+=trial
                A=next(x for x in trial if x['threshold']==.05)
                if j==0: cap=A['steps']
                quality=lambda x:(x['tw'],x['steps'],abs(x['threshold']-.05))
                allowed=[x for x in trial if x['steps']<=cap]
                B=min(allowed,key=quality) if allowed else min(trial,key=lambda x:x['steps'])
                if j==0: target=B['steps']
                diff=lambda x:abs(x['steps']/target-1)
                near=[x for x in trial if diff(x)<=.05]
                C=min(near,key=quality) if near else min(trial,key=lambda x:(diff(x),quality(x)))
                for mode,x in zip('ABC',[A,B,C]):
                    choices.append(dict(**x,mode=mode,cap=cap,target=target,deviation=x['steps']/target-1))
    pd.DataFrame(trials).to_csv(T/'search.csv',index=False)
    pd.DataFrame(choices).to_csv(T/'thresholds.csv',index=False)
    print('FROZEN',sha((T/'thresholds.csv').read_bytes()))
if __name__=='__main__':calibrate()

from oracle import *
def check():
    gt=np.zeros((5,3))
    x=np.array([[0,4,2,2,0],[3,0,0,0,1],[1,4,0,0,5]],float)
    data={k:np.column_stack((v,gt[:,1:])) for k,v in zip([20,40,60],x)}
    d=np.array([1,1,0,0,1],bool)
    ids=np.array([1,2,2,0,-1])
    s,i,p,o,c,t=solve(data,60,gt,d,ids,True)
    assert s['D']['overall']==0 and s['C']['overall']>0 and len(o)==3
    assert i['t_static']==40 and t.tolist()==[20,40,40,40,20]
    for mask in [np.ones_like(d),np.zeros_like(d)]:
        s,i,*_=solve(data,20,gt,mask,ids,True)
        assert s['B']==s['C'] and None in s['E'].values()
    rng=np.random.default_rng(42)
    for _ in range(100):
        solve({j:rng.normal(size=gt.shape) for j in range(8)},3,gt,d,ids,True)
    print('TEST_OK')
if __name__=='__main__':check()

import sys
from validate19 import *
from base17 import counts

work=Path('.cache/twentieth')
work.mkdir(parents=True,exist_ok=True)
seeds=[1642,47621,615882,10816,93256,271828,451902]
weights=np.r_[0,discount,np.zeros(300)]

def catalog(d):
    y,n,t,c,b=get(d if d<5 else 8)
    m=experts(d if d<5 else 8,n)
    if d>=8:
        start=sum(counts[:d-8])
        end=start+counts[d-8]
        ix=slice(n[:start].sum(),n[:end].sum())
        y,t,c,b,m=[a[ix] for a in [y,t,c,b,m]]
        n=n[start:end]
    return y,n,t,c,b,m

def init():
    return learn(),fit(),fit_risk(),fit_intent(),repeats(2)

def build(d,models,series=(),sampler=masks):
    model,mods,risk,intent,predictor=models
    y,n,t,c,b,m=catalog(d)
    f=fields(d,n)
    price=prices(d,n)
    x,q=factors(d,n)
    pre=infer(x,q,intent,n)['edge']
    data=lookup(d)
    def one(mask,key):
        name=work/f'{d}_{key}.npz'
        if '--cached' in sys.argv and name.exists():
            return
        if key=='full':
            _,old,new,flag,_,_=sample(d if d<5 else 8)
            start=sum(counts[:d-8]) if d>=8 else 0
            offset=get(8)[1][:start].sum() if d>=8 else 0
            old,new=[z[offset:offset+len(y)] for z in [old,new]]
            flag=flag[start:start+len(n)]
            rows=np.ones(len(y),bool)
            k=n
        else:
            new,rows,k,rule,flag=score(data,mask,t,c,predictor)
            old=b[rows]+rule
        h=cast(baseline(model,mods,data,mask,old,new,flag,k,t[rows],b[rows],m[rows],price[rows]))
        h['rows']=np.flatnonzero(rows)
        pair=decide(h,m,t,b,f,risk)['plus']
        off=.2*pre[rows]+damp(data,mask)
        pos=adjust(h,pair,off)
        v=h['value'].astype(float)+off
        v[pair[0]]=v[pair[1]]
        p=np.column_stack([h[j] for j in ['a','b','r','e']]+[pos])
        assert p.max()<256 and p.min()==1
        if key=='full' and d>=3:
            ref=root/f'final_{d if d<5 else 8}.npy'
            if ref.exists():
                np.testing.assert_array_equal(np.load(ref)[offset:offset+len(pos)],pos)
        scores=np.column_stack([old,h['recent'],h['z'],h['value'],v])
        keys=np.flatnonzero(mask[data[2]])
        assert np.array_equal(n[keys],k)
        np.savez(name,idx=keys.astype('i'),flag=flag.astype('i1'),p=p.astype('u1'),v=scores.astype('f'))
    one(np.ones(len(data[0]),bool),'full')
    print(d,'full',flush=True)
    for seed,cycles in series:
        for i,mask in enumerate(sampler(data,seed,cycles)):
            one(mask,f'{seed}_{i}')
            if i%15==14:
                print(d,seed,i+1,flush=True)

if __name__=='__main__':
    models=init()
    build(3,models)
    if '--check' in sys.argv:
        build(4,models,[(seed,12) for seed in seeds])
    for d in range(8,13):
        build(d,models)

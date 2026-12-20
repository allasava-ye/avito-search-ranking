from pathlib import Path
import numpy as np
import pandas as pd
from rank16 import forecasts, lookup, score, local, ranks, evaluate, source, split, sizes
from rank15 import center,load
from metric import ideal,discount
from categories16 import categories

folder = Path('.cache/seventeenth')
folder.mkdir(exist_ok=True,parents=True)
counts = [5965,6255,5627,6107,5414]

def masks(data,seed,cycles):
    n,g,active=data[:3]
    rng=np.random.default_rng(seed)
    if seed==10816:
        cats=categories(4)
        keys=[np.bincount(categories(j)) for j in range(8,13)]
    for it in range(cycles):
        for j,total in enumerate(counts):
            subset=np.zeros(len(n),bool)
            if seed==615882:
                num=np.diff(np.round(np.cumsum([0]+counts)*10466/sum(counts)).astype('i'))[j]
                for ix,m in [(active,num),(~active,total-num)]:
                    subset[rng.choice(np.flatnonzero(ix),m,replace=False)]=1
            elif seed==10816:
                hist=keys[j]
                for k in np.flatnonzero(hist):
                    subset[rng.choice(np.flatnonzero(cats==k),hist[k],replace=False)]=1
            else:
                subset[rng.choice(len(n),total,replace=False)]=1
            assert subset.sum()==total
            yield subset

def build(d,seeds):
    y,n,t,c,m=forecasts(d,2 if d<5 else 4)
    raw=local(d,n)
    start=n.cumsum()-n
    def save(key,vals):
        new,rows,k,rule,flag=vals
        old=raw[rows]+rule
        a,b=ranks(old,k),ranks(new,k)
        if key=='full':
            if d<5:
                u,v=evaluate(y,k,old),evaluate(y,k,new)
                print(d,u.mean(),v.mean(),((u>0)&(v==0)).sum(),flush=True)
        np.savez_compressed(folder/f'{d}_{key}.npz',old=old,new=new,flag=flag,idx=np.flatnonzero(rows[start]).astype('i'),a=a.astype('i1'),b=b.astype('i1'))
    np.savez(folder/f'data{d}.npz',y=y,n=n,t=t,c=c,raw=raw)
    offset=0
    pieces=[]
    for j in split(d)[1]:
        data=lookup(j)
        end=offset+data[0][data[2]].sum()
        def pred(mask):
            return score(data,mask,t[offset:end],c[offset:end],m)
        pieces.append(pred(np.ones(len(data[0]),bool)))
        if d<5:
            save('full',pieces[-1])
            for seed,cycles in seeds:
                for i,mask in enumerate(masks(data,seed,cycles)):
                    save(f'{seed}_{i}',pred(mask))
                print('samples',d,seed,flush=True)
        offset=end
    if d==8:
        save('full',[np.concatenate(items) for items in zip(*pieces)])

def get(d):
    info=np.load(folder/f'data{d}.npz')
    return tuple(info[k] for k in ('y','n','t','c','raw'))

def sample(d,key='full'):
    u=np.load(folder/f'{d}_{key}.npz')
    return tuple(u[k] for k in ('idx','old','new','flag','a','b'))

if __name__=='__main__':
    import sys
    for d in map(int,sys.argv[1:]):
        build(d,[])

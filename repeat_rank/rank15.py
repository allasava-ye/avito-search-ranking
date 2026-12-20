import sys
import numpy as np
import pandas as pd
from market15 import labels, root, source, split, sizes, evaluate
from thin15 import lookup, link, boosts

def load(d,name):
    return np.load(root/f'{name}_{d}.npy')

def center(a,n):
    return a-np.repeat(np.add.reduceat(a,n.cumsum()-n)/n,n)

def local(d,n):
    a,b,c = [center(load(d,key),n) for key in ['behaviour/past','lex/score','click180']]
    return .25*a+.4*b+.35*c+.08*load(d,'words')

def score(d):
    y,n = labels(split(d)[1])
    raw = local(d,n)
    out = []
    for day in split(d)[1]:
        data = lookup(day)
        c,k,active,rows = link(data,np.ones(len(data[0]),bool))
        out.append(boosts(c)[active.repeat(k)])
    delta = np.concatenate(out)
    assert len(delta)==len(raw)==n.sum()
    return raw,delta

def ranks(z,n):
    group=np.arange(len(n)).repeat(n)
    idx=np.lexsort((-z,group))
    pos=np.empty(len(z),'i')
    pos[idx]=np.arange(len(z))-(n.cumsum()-n).repeat(n)+1
    return pos

def report(d, current=False):
    raw,delta=score(d)
    y,n=labels(split(d)[1])
    s=raw if current else raw+delta
    assert np.isfinite(s).all()
    order=ranks(s,n)
    np.save(root / (f'current_{d}.npy' if current else f'choice_{d}.npy'),order)
    if d<5:
        for name,z in [('local',raw),('batch',raw+delta)]:
            v=evaluate(y,n,z)
            print(d,name,len(v),v.mean(),(v>0).sum(),flush=True)
        np.testing.assert_array_equal(evaluate(y,n,s),evaluate(y,n,-order))
    else:
        frame=pd.concat([source(j,['search_id','item_id']) for j in split(d)[1]],ignore_index=True)
        frame['score']=101-order
        frame.to_csv(root/'pred.csv',index=False)
        print(d,len(frame),len(n),flush=True)

if __name__ == '__main__':
    for d in (int(arg) for arg in sys.argv[1:] if arg.isdigit()):
        report(d, '--current' in sys.argv)

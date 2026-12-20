import sys
import numpy as np
import pandas as pd
from calibrate16 import calibrate, design, path
from market15 import source, split, sizes, evaluate
from rank15 import local, ranks
from repeat16 import lookup, block, fit
from special16 import apply

def forecasts(d, history):
    w = calibrate(history)
    x,z,n,y = design(d)
    current = z+.25*(x@w)
    return y,n,current,apply(d,n,current),fit(history)

def score(data,mask,plain,cold,model):
    rows,n,rule,flag,hit,x = block(data,mask)
    term = np.zeros(len(rule))
    if len(x):
        term[hit] = model.predict(x,raw_score=True,num_threads=2)
    raw = plain[rows]+.7*rule+.3*term
    result = np.where((flag==0).repeat(n),cold[rows],raw)
    return result,rows,n,rule,flag

def run(d,history,current=False):
    y,n,plain,cold,model = forecasts(d,history)
    assert np.isfinite(plain).all() and np.isfinite(cold).all()
    pieces = []
    offset = 0
    for j in split(d)[1]:
        data = lookup(j)
        k = data[0][data[2]]
        end = offset+k.sum()
        z,rows,count,rule,flag = score(data,np.ones(len(data[0]),bool),plain[offset:end],cold[offset:end],model)
        assert np.array_equal(count,k) and rows.all()
        pieces.append(z)
        offset = end
    assert offset==len(y)
    z = cold if current else np.concatenate(pieces)
    assert np.isfinite(z).all()
    order = ranks(z,n)
    tag = 'current' if current else 'choice'
    np.save(path/f'{tag}_{d}.npy',order)
    if d<5:
        v = evaluate(y,n,z)
        np.testing.assert_array_equal(v,evaluate(y,n,-order))
        print(d,len(n),v.mean(),(v>0).sum(),flush=True)
    else:
        f = pd.concat([source(j,['search_id','item_id']) for j in split(d)[1]],ignore_index=True)
        assert np.array_equal(n,sizes(f.search_id))
        assert not f.duplicated().any() and len(f)==979632
        f['score'] = 101-order
        f.to_csv(path/f'{tag}.csv', index=False)
        print(d,len(n),len(f),flush=True)

if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg.isdigit():
            day = int(arg)
            run(day,2 if day<5 else 4,'--current' in sys.argv)

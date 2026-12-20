import numpy as np
import pandas as pd
from rank16 import lookup,forecasts,score,path,local,sizes,evaluate

def categories(day):
    f = pd.read_parquet(f'.cache/day_{day}.parquet',columns=['search_id','category'])
    n = sizes(f.search_id)
    return f.category.to_numpy()[n.cumsum()-n]

def check():
    day = 4
    a = lookup(day)
    y,n,t,c,m = forecasts(day,2)
    raw = local(day,n)
    cats = categories(day)
    keys = [np.bincount(categories(j)) for j in range(8,13)]
    records = []
    rng = np.random.default_rng(10816)
    for it in range(12):
        for j,hist in enumerate(keys):
            subset = np.zeros(len(cats),bool)
            for k in np.flatnonzero(hist):
                pool = np.flatnonzero(cats==k)
                subset[rng.choice(pool,hist[k],replace=False)] = 1
            assert np.array_equal(np.bincount(cats[subset]),hist)
            z,r,k,delta,flag = score(a,subset,t,c,m)
            v = evaluate(y[r],k,z)
            u = evaluate(y[r],k,raw[r]+delta)
            records.append([it,j+8,hist.sum(),len(k),u.mean(),v.mean(),(v-u).mean(),
                            u[flag==0].mean(),v[flag==0].mean()])
    results = pd.DataFrame(records,columns='cycle day searches active v15 v16 delta none_v15 none_v16'.split())
    results.to_csv(path/'categories.csv',index=False,float_format='%.10f')
    print((results.delta>0).sum(),results.mean().round(7).to_dict(),flush=True)
    print(results.groupby('day').mean().round(6).to_string())

if __name__=='__main__':
    check()

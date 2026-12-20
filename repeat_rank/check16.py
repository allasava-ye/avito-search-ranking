import numpy as np
import pandas as pd
from metric import reference, evaluate, sizes
from market15 import source
from rank15 import local, ranks
from rank16 import forecasts, lookup, path, score

def interval(change,query):
    rng = np.random.default_rng(116)
    codes = pd.factorize(query)[0]
    total = np.bincount(codes,weights=change)
    count = np.bincount(codes)
    v = []
    for _ in range(40):
        ids = rng.integers(len(total),size=(100,len(total)))
        v.extend(total[ids].sum(1)/count[ids].sum(1))
    return np.quantile(v,[.025,.975])

def unique(data,mask):
    n,g,active,ids = data[:4]
    idx = ids[mask[g]]
    size = n[mask]
    once = np.bincount(idx)[idx]==1
    return np.minimum.reduceat(once,size.cumsum()-size)[active[mask]]

def check():
    day = 4
    data = lookup(day)
    y,n,plain,cold,model = forecasts(day,2)
    raw = local(day,n)
    start = n.cumsum()-n
    mask = np.ones(len(data[0]),bool)
    z,rows,count,rule,flag = score(data,mask,plain,cold,model)
    strict = unique(data,mask)
    assert rows.all() and np.array_equal(n,count) and not flag[strict].any()
    old = raw+rule
    a,b = ranks(old,n),ranks(z,n)
    np.testing.assert_array_equal(b,np.load(path/'choice_4.npy'))
    u = evaluate(y,n,old)
    v = evaluate(y,n,z)
    current = evaluate(y,n,cold)
    f = source(day,['search_id','item_id','query','target','user_views_7d'])
    q = f['query'].iloc[start].fillna('').str.lower().str.replace('ё','е').str.split().str.join(' ').to_numpy()
    fresh = f.user_views_7d.iloc[start].fillna(0).to_numpy()==0
    check = reference(f[['search_id','item_id','target']].assign(score=101-b))
    assert np.array_equal(check.index,f.search_id.iloc[start])
    np.testing.assert_allclose(v,check.to_numpy(),rtol=0,atol=2e-15)
    changed = np.maximum.reduceat((a<=10)!=(b<=10),start)
    before = np.minimum.reduceat(np.where(y>0,a,999),start)
    after = np.minimum.reduceat(np.where(y>0,b,999),start)
    segments = {'all':mask[data[2]],'no_match':flag==0,'unique_item':strict,
                'earlier_only':flag==1,'later_only':flag==2,'earlier_and_later':flag==3,
                'no_later':flag<2,'views_zero_or_missing':fresh,'has_history':~fresh,
                'short':n<35,'typical':n==35,'long':n>35}
    records = []
    for name,i in segments.items():
        lo,hi = interval(v[i]-u[i],q[i])
        recovered = i&(u==0)&(v>0)
        lost = i&(v==0)&(u>0)
        rec = dict(segment=name,count=i.sum(),v15=u[i].mean(),v16=v[i].mean(),
                   delta=(v[i]-u[i]).mean(),ci_low=lo,ci_high=hi,current=current[i].mean(),
                   changed=changed[i].sum(),recovered=recovered.sum(),lost=lost.sum(),
                   deeper20=(recovered&(before>20)).sum())
        for j in [1,5,10]:
            rec['v15_hit'+str(j)] = (before[i]<=j).sum()
            rec['v16_hit'+str(j)] = (after[i]<=j).sum()
        records.append(rec)
    df = pd.DataFrame(records)
    print(df.iloc[:7].round(7).to_string(index=False),flush=True)
    df.to_csv(path/'segments.csv',index=False,float_format='%.10f')
    pd.DataFrame(dict(search_id=f.search_id.to_numpy()[start],count=n,group=flag,strict=strict,
                      v15=u,v16=v,first_v15=before,first_v16=after,changed=changed)).to_csv(
                          path/'day4.csv',index=False,float_format='%.10f')
    print('contacts',[(y[(rank<=10)]==3).sum() for rank in [a,b]],flush=True)
    counts = [len(sizes(source(j,['search_id']).search_id)) for j in range(8,13)]
    trials = []
    for seed in [1642,47621,615882]:
        rng = np.random.default_rng(seed)
        for t in range(12):
            for j,total in enumerate(counts):
                subset = np.zeros(len(mask),bool)
                if seed==615882:
                    expected = np.round(np.cumsum([0]+counts)*10466/sum(counts)).astype('i')
                    pos = np.diff(expected)[j]
                    for ix,m in [(data[2],pos),(~data[2],total-pos)]:
                        subset[rng.choice(np.flatnonzero(ix),m,replace=False)] = 1
                else:
                    subset[rng.choice(len(mask),total,replace=False)] = 1
                new,r,k,delta,which = score(data,subset,plain,cold,model)
                old = evaluate(y[r],k,raw[r]+delta)
                new = evaluate(y[r],k,new)
                single = unique(data,subset)
                assert np.array_equal(k,n[subset[data[2]]]) and not which[single].any()
                record = dict(seed=seed,cycle=t,day=j+8,searches=total,active=len(k),v15=old.mean(),
                              v16=new.mean(),delta=(new-old).mean(),recovered=((new>0)&(old==0)).sum(),
                              lost=((new==0)&(old>0)).sum())
                for name,ix in [('none',which==0),('unique',single),('later',which>=2)]:
                    record[name] = ix.sum()
                    record[name+'_v15'] = old[ix].mean()
                    record[name+'_v16'] = new[ix].mean()
                trials.append(record)
        table = pd.DataFrame(trials)
        sub = table[table.seed==seed]
        print(seed,len(sub),int((sub.delta>0).sum()),sub.v15.mean(),sub.v16.mean(),sub.v16.min(),sub.v16.max(),flush=True)
        table.to_csv(path/'samples.csv',index=False,float_format='%.10f')

if __name__=='__main__':
    check()

from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from metric import sizes, ideal, evaluate

root = Path('.cache/fifteenth')
root.mkdir(parents=True, exist_ok=True)
words = re.compile('[a-zа-я]+|[0-9]+')
numbers = re.compile('[0-9]+')

def source(day, columns=None):
    f = pd.read_parquet(f'.cache/day_{day}.parquet', columns=columns)
    if day < 5:
        f = f[f.groupby('search_id', sort=False).target.transform('max') > 0]
    return f.reset_index(drop=True)

def split(day):
    return list(range(day - 1 if day < 5 else 5)), [day] if day < 5 else list(range(8, 13))

def labels(days):
    def read(d):
        cols = ['search_id'] + (['target'] if d < 5 else [])
        f = source(d, cols)
        y = f.target.to_numpy() if d < 5 else np.zeros(len(f))
        return y, sizes(f.search_id)
    return tuple(np.concatenate(a) for a in zip(*(read(d) for d in days)))

def chunks(n, lim=1500000):
    start = n.cumsum() - n
    for m in np.unique(n):
        pos = np.flatnonzero(n == m)
        for block in np.array_split(pos, 1 + len(pos) * m * m // lim):
            if len(block):
                yield start[block, None] + np.arange(m)

def lexical(q, t):
    a, b = words.findall(q), words.findall(t)
    na, nb = set(numbers.findall(q)), set(numbers.findall(t))
    aq, bt = {x[:4] for x in a}, {x[:4] for x in b}
    both = len(aq & bt)
    return (len(t), len(b), len(q), len(a), len(set(a) & set(b)) / max(1, len(set(a))),
            both / max(1, len(aq)), both / max(1, len(bt)), len(na), len(nb),
            len(na - nb), len(nb - na), bool(na & nb), t.startswith(q), q in t, q == t,
            fuzz.ratio(q,t) / 100, fuzz.token_set_ratio(q,t) / 100, fuzz.partial_ratio(q,t) / 100,
            sum(c in '-/.,+()' for c in t), sum(len(x) == 1 for x in b))

def features(f):
    n = sizes(f.search_id)
    g = np.repeat(np.arange(len(n)), n)
    def val(col, default=0):
        return f[col].fillna(default).to_numpy('f')
    p = val('pctr')
    price = val('price')
    lp = np.log1p(price)
    age = val('item_age_days')
    a = np.log1p(age)
    b = val('price_vs_user_logcat_median_7d')
    h = val('user_logcat_views_7d')
    seen = val('user_item_views_7d')
    day = int(f.day.iloc[0])
    x = dict(size=n[g], cat=val('category'), loc=val('location_id'), price=lp,
             round100=price % 100 == 0, round500=price % 500 == 0, round1000=price % 1000 == 0,
             odd=price % 10, price99=price % 100, age=a, hour=age % 1, fresh=age < 1,
             p=p, high=p > .174, known=val('user_known'), hist=val('user_history_present'),
             views=np.log1p(val('user_views_7d')), focus=np.log1p(h),
             share=val('user_logcat_view_share_7d'), item=np.log1p(seen),
             last=np.log1p(val('user_item_hours_since_view', 250)), repeat=seen > 0,
             lastcat=np.log1p(val('user_logcat_hours_since_view', 250)),
             money=np.log1p(val('user_logcat_median_view_price_7d')), budget=b,
             distance=abs(b), hasbudget=f.price_vs_user_logcat_median_7d.notna().to_numpy(),
             brandnew=age < 7, mechanical=(age - day) % 7)
    def clean(s):
        return s.fillna('').str.lower().str.replace('ё','е',regex=False).tolist()
    t = clean(f.title)
    q = clean(f['query'])
    lex = np.array([lexical(i,j) for i,j in zip(q,t)], 'f')
    x.update(zip('len tokens qlen qtokens exact recall precision nq nt nmiss nextra number prefix substring same ratio token partial marks single'.split(), lex.T))
    x['capital'] = f.title.fillna('').str.count('[А-ЯA-Z]').to_numpy('f') / (1 + x['len'])
    x['logit'] = np.log((.003 + p) / (1.003 - p))
    x['lowp'] = np.where(p > .174, (p - .264) / .04, (p - .068) / .025)
    x['strength'] = x['recall'] + x['precision'] + x['ratio'] + .4 * (x['number'] - x['nmiss'])
    fields = ['price','age','p','lowp','distance','strength','len','focus','high','recall','ratio','exact','nmiss','precision','item','lastcat','money','capital','tokens']
    def write(k, idx, arr):
        if k not in x:
            x[k] = np.empty(len(f), 'f')
        x[k][idx] = arr
    for idx in chunks(n):
        m = idx.shape[1]
        ar = np.arange(m)
        for name in fields:
            z = x[name][idx].astype('f')
            diff = z - z.mean(1,keepdims=True)
            write(name+'_delta',idx,diff)
            if name in fields[:11]:
                sigma = z.std(1,keepdims=True)
                write(name+'_std',idx,sigma)
                write(name+'_z',idx,diff / (sigma + 1e-5))
                rank = (z[:,None,:] < z[:,:,None]).sum(2) + .5 * (z[:,None,:] == z[:,:,None]).sum(2)
                write(name+'_pct',idx,rank / m)
            if name in fields[:6]:
                write(name+'_med',idx,z - np.median(z,axis=1,keepdims=True))
                write(name+'_gap',idx,z - z.max(1,keepdims=True))
                write(name+'_floor',idx,z - z.min(1,keepdims=True))
        def pair(arr):
            z = arr[idx]
            return z[:,None,:] - z[:,:,None]
        dp, dc, da, dt, du = (pair(s) for s in [p,lp,a,x['strength'],abs(b)])
        other = ar[:,None] != ar
        for key, cond in [('higher',dp>0),('near',abs(dc)<.35),('equal',dc==0),('sim',abs(dt)<.35),
                          ('best',(dp>=0)&(dc<=0)&(dt>=0)&(da<=0)),('cheap',(dp>0)&(dc<=0)),
                          ('recent',(dp>0)&(da<=0)),('intent',(du<=0)&(dt>=0)&(dp>0)),
                          ('family',(abs(dc)<.45)&(abs(dt)<.5))]:
            mask = cond & other
            count = mask.sum(2)
            write(key+'_share',idx,count / m)
            if key in ['near','sim','higher','family']:
                for k, v in [('p',dp),('cost',dc),('days',da),('text',dt)]:
                    write(key+'_'+k,idx,(v * mask).sum(2) / np.maximum(1,count))
                write(key+'_maxp',idx,np.where(mask,dp,-1).max(2))
                write(key+'_strong',idx,((dp > 0)&mask).sum(2) / np.maximum(1,count))
        sp = np.sort(p[idx])
        s = np.diff(sp,axis=1,prepend=sp[:,:1])
        edge = s.argmax(1)
        write('split',idx,p[idx] >= sp[np.arange(len(idx)),edge,None])
        write('jump',idx,s.max(1,keepdims=True))
        write('mass',idx,edge[:,None]/m)
        k = min(m,10)
        write('cut',idx,p[idx] - sp[:, -k,None])
        write('edge',idx,np.where(other,abs(dp),2).min(2))
    return pd.DataFrame(x,dtype='float32')

def build(d):
    f = source(d)
    x = features(f.drop(columns=['target'],errors='ignore'))
    assert np.isfinite(x.to_numpy()).all()
    x.to_parquet(root / f'market_{d}.parquet', index=False)
    print(d,x.shape,flush=True)

if __name__ == '__main__':
    for d in map(int,sys.argv[1:]):
        build(d)

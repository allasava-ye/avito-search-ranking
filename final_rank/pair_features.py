import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process


def ids(n):
    return n.cumsum() - n, np.repeat(np.arange(len(n)), n)


def z(x, n):
    s, g = ids(n)
    x = x.astype(float) - (np.add.reduceat(x.astype(float), s) / n)[g]
    return (x / np.sqrt(np.add.reduceat(x * x, s) / n)[g].clip(0.00001)).clip(-4, 4)


def raw_features(f):
    n = f.groupby('search_id', sort=False).size().to_numpy()
    s, g = ids(n)
    assert np.array_equal(pd.factorize(f.search_id)[0], g)
    h = f['query'].iloc[s].astype('string').fillna('').str.lower().str.replace('ё', 'е').str.split().str.join(' ')
    query = pd.util.hash_pandas_object(h, index=False).to_numpy()

    def vals(name, fill=-1):
        return f[name].fillna(fill).to_numpy(dtype=float)

    p = vals('pctr')
    price = np.log1p(vals('price', 0).clip(0))
    age0 = vals('item_age_days', 0)
    age = np.log1p(age0.clip(0))
    budget = vals('price_vs_user_logcat_median_7d', 0)
    hist = vals('user_item_views_7d')
    loc = vals('location_id')
    a = dict(
        category=vals('category'),
        length=n[g],
        prob=p,
        price=price,
        age=age,
        budget=budget,
        abs_budget=abs(budget),
        history=hist,
        share=vals('user_logcat_view_share_7d'),
        views=vals('user_views_7d'),
        cat_views=vals('user_logcat_views_7d'),
        last=vals('user_item_hours_since_view'),
        cat_last=vals('user_logcat_hours_since_view'),
        known=vals('user_known'),
        recent_views=vals('user_history_present'),
    )
    clean = re.compile(r'[^а-яa-z0-9]+')

    def to_text(t):
        return clean.sub(' ', t.lower().replace('ё', 'е')).strip()

    q = np.array([to_text(t) for t in h], dtype=object)[g]
    t = np.array([to_text(t) for t in f.title.fillna('')], dtype=object)
    a['similarity'] = process.cpdist(q, t, scorer=fuzz.token_set_ratio) / 100
    a['sorted'] = process.cpdist(q, t, scorer=fuzz.token_sort_ratio) / 100
    a['partial'] = process.cpdist(q, t, scorer=fuzz.partial_ratio) / 100
    digits = re.compile(r'[0-9]+')

    def word_features(u, v):
        qw, tw = set(u.split()), set(v.split())
        qd, td = set(digits.findall(u)), set(digits.findall(v))
        return (
            len(qw),
            len(tw),
            len(v),
            len(qw & tw) / max(1, len(qw)),
            len(qd - td),
            len(td - qd),
            len(qd & td),
            v.startswith(u),
        )

    x = np.array([word_features(u, v) for u, v in zip(q, t)], dtype='f')
    a.update(zip('qlen words chars overlap missing extra matched starts'.split(), x.T))
    for k in ['prob', 'price', 'age', 'similarity', 'partial', 'abs_budget', 'share', 'history']:
        v = a[k]
        a['z_' + k] = z(v, n)
        a['sd_' + k] = np.sqrt(np.add.reduceat((v - (np.add.reduceat(v, s) / n)[g]) ** 2, s) / n)[g]
    more = np.zeros((len(f), 18), dtype='f')
    for start, count in zip(s, n):
        b = slice(start, start + count)
        text = t[b]
        sim = process.cdist(text, text, scorer=fuzz.token_sort_ratio) / 100
        same = (loc[b, None] == loc[b]) & (loc[b, None] >= 0)
        diff = price[b, None] - price[b]
        peers = (sim >= 0.65) & (abs(diff) < 0.7)
        np.fill_diagonal(sim, 0)
        k = peers.sum(1)

        def local(v, b=b, peers=peers, k=k):
            return v[b] - peers @ v[b] / k.clip(1)

        time = abs(age0[b, None] - age0[b])
        batches = (time < 4.001) & (abs(time - np.round(time)) < 1 / 1440)
        np.fill_diagonal(batches, False)
        view = hist[b] > 0
        more[b] = np.column_stack(
            [
                same.mean(1),
                (same @ view.astype(float)),
                sim.max(1),
                sim.mean(1),
                k,
                local(p),
                local(age),
                local(price),
                local(a['overlap']),
                (peers & (diff > 0)).sum(1),
                ((diff > 0) & (p[b, None] < p[b]) & (age[b, None] > age[b])).sum(1),
                batches.sum(1),
                (sim * batches).max(1),
                age[b] == age[b].min(),
                np.full(count, view.sum()),
                (sim * view).max(1),
                (abs(diff) < 0.05).sum(1),
                (sim == 1).sum(1),
            ]
        )
    a.update(
        zip(
            (
                'local local_views closest density peer_n peer_p peer_age peer_price peer_words '
                'cheaper dominated batch batch_sim fresh seen near_seen price_count duplicates'
            ).split(),
            more.T,
        )
    )
    return dict(
        n=n,
        query=query,
        x=np.column_stack(list(a.values())).astype('f'),
        names=np.array(list(a)),
        title=pd.util.hash_array(t),
        location=loc,
    )

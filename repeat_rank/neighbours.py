from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import HashingVectorizer

from metric import sizes
from thin15 import link, lookup
from market15 import source
from rank21 import prepare, environment, prior14, rank_all21, fit_rank21, holdout21, fit_final, ranks

folder = Path('.cache/sixth_step')


def day(d):
    cols = 'search_id item_id item_age_days user_views_7d pctr location_id user_logcat_hours_since_view user_logcat_views_7d user_logcat_median_view_price_7d user_known query'.split()
    if d < 5:
        cols.append('target')
    f = pd.read_parquet(f'.cache/day_{d}.parquet', columns=cols)
    n = sizes(f.search_id)
    v = lambda k: f[k].fillna(-1).to_numpy()
    return dict(
        n=n,
        g=np.arange(len(n)).repeat(n),
        item=f.item_id,
        age=v('item_age_days'),
        u=v('user_views_7d'),
        p=v('pctr'),
        loc=v('location_id'),
        hour=v('user_logcat_hours_since_view'),
        cnt=v('user_logcat_views_7d'),
        med=v('user_logcat_median_view_price_7d'),
        known=v('user_known'),
        q=pd.util.hash_pandas_object(f['query'], index=False).to_numpy(),
        y=v('target') if d < 5 else np.zeros(len(f)),
    )


def more(d):
    data = day(d)
    f = pd.read_parquet(
        f'.cache/day_{d}.parquet',
        columns=['price', 'user_item_views_7d', 'user_item_hours_since_view', 'price_vs_user_logcat_median_7d'],
    )
    data.update(
        cost=np.log1p(f.price.fillna(0).to_numpy()),
        seen=f.user_item_views_7d.fillna(-1).to_numpy(),
        when=f.user_item_hours_since_view.fillna(-1).to_numpy(),
        value=f.price_vs_user_logcat_median_7d.fillna(0).to_numpy(),
    )
    n, g, p = data['n'], data['g'], data['p']
    ids = pd.factorize(data.pop('item'))[0]
    s = n.cumsum() - n
    data['idx'] = np.lexsort((np.arange(len(g)), data['age'], data['u'], ids))
    data['ids'] = ids

    def rel(x):
        mean = np.add.reduceat(x, s) / n
        z = x - mean[g]
        sigma = np.sqrt(np.add.reduceat(z * z, s) / n)
        return [ranks(x, n) / n[g], z, z / (sigma[g] + 1e-4), sigma[g]]

    data['x'] = np.column_stack(
        [
            p,
            p > 0.174,
            n[g],
            data['known'],
            data['u'],
            data['cnt'],
            data['hour'] >= 0,
            data['seen'],
            data['when'],
            data['value'],
            data['cost'],
            data['age'],
            *rel(p),
            *rel(data['cost']),
            *rel(np.log1p(data['age'])),
            *rel(data['cnt']),
        ]
    ).astype('f')
    return data


def signal(a, mask, keep):
    n, g, p, age, ids, user, order = [a[k] for k in ['n', 'g', 'p', 'age', 'ids', 'u', 'idx']]
    i = order[mask[g[order]]]
    l, r = i[:-1], i[1:]
    same = (ids[l] == ids[r]) & (user[l] == user[r]) & (user[l] >= 0)
    l, r = l[same], r[same]
    future = np.full(len(p), -1)
    past = future.copy()
    future[l] = r
    past[r] = l
    ix = np.flatnonzero(mask[g] & keep[g])
    kept = (future[ix] >= 0) | (past[ix] >= 0)
    h = ix[kept]
    cols = []

    def side(src, dst, direction):
        order = np.argsort(src)
        src, dst = src[order], dst[order]
        pair = g[src] * len(n) + g[dst]
        _, k, num = np.unique(pair, return_inverse=True, return_counts=True)
        diff = (p[dst] - p[src]) * direction
        lp = np.log((p[dst] + 0.002) / (p[src] + 0.002)) * direction
        dt = (age[dst].astype(float) - age[src]) * 86400
        tau = (a['hour'][dst] - a['hour'][src]) * 3600
        known = a['hour'][src] >= 0
        ref = (a['cnt'][dst] == a['cnt'][src]) & (a['med'][dst] == a['med'][src])
        stable = abs(diff) < 0.004

        def peer(x):
            return (np.bincount(k, weights=x)[k] - x) / (num[k] - 1).clip(1)

        def group(x):
            return np.bincount(g[src], weights=x, minlength=len(n))[g[src]]

        avg = peer(diff)
        normalized = peer(lp)
        gap = diff - avg
        shift = lp - normalized
        dt = np.abs(dt)
        sim = a['q'][src] == a['q'][dst]
        city = a['loc'][src] == a['loc'][dst]
        match = known & (abs(dt - abs(tau)) < 8) & ref
        vals = [
            dt,
            sim,
            city,
            ref,
            known,
            match,
            abs(dt - abs(tau)),
            a['known'][src] == a['known'][dst],
            n[g[dst]],
            p[dst],
            diff,
            abs(diff),
            lp,
            avg,
            normalized,
            gap,
            shift,
            abs(gap),
            peer(stable),
            peer(abs(diff)),
            peer(diff > 0.01),
            peer(diff < -0.01),
            peer(abs(gap)),
            peer(abs(shift)),
            peer(diff.clip(-0.006, 0.006)),
            num[k],
            num[k] / n[g[src]],
            num[k] / n[g[dst]],
            group(stable),
            group(diff > 0.01),
            group(diff < -0.01),
            group(np.ones(len(diff))),
            group(abs(diff)),
            group(abs(gap)),
            group(sim),
            group(match),
            a['x'][dst, 12],
            a['x'][dst, 13],
            a['x'][dst, 14],
            a['x'][dst, 12] - a['x'][src, 12],
            a['x'][dst, 13] - a['x'][src, 13],
            a['x'][dst, 14] - a['x'][src, 14],
        ]
        j = np.searchsorted(src, h).clip(max=len(src) - 1)
        present = src[j] == h
        cols.append(present)
        cols.extend(np.where(present, x[j], 0) for x in vals)

    side(l, r, 1)
    side(r, l, -1)
    for idx in [future, past]:
        x = idx[h]
        first = x
        for step in range(3):
            x = np.where(x >= 0, idx[x], -1)
            cols.extend(
                [
                    x >= 0,
                    np.where(x >= 0, p[x] - p[h], 0),
                    np.where(x >= 0, p[x] - p[first], 0),
                    np.where(x >= 0, abs(age[x] - age[h]) * 86400, 0),
                ]
            )
    cols.extend([cols[11] - cols[54], cols[11] + cols[54], np.abs(cols[11]) - np.abs(cols[54])])
    x = np.column_stack([a['x'][h], *cols]).astype('f')
    return h, kept, x


def fit_signals(days):
    xs = []
    ys = []
    for d in days:
        a = more(d)
        rng = np.random.default_rng(952 + d)
        sets = [np.ones(len(a['n']), bool)]
        for it in range(1):
            for ix in np.array_split(rng.permutation(len(a['n'])), 3):
                mask = np.zeros(len(a['n']), bool)
                mask[ix] = 1
                sets.append(mask)
        for mask in sets:
            h, kept, x = signal(a, mask, np.ones_like(mask))
            xs.append(x)
            ys.append(a['y'][h])
        print('training', d, len(ys[-1]), flush=True)
    y = np.concatenate(ys)
    x = np.vstack(xs)
    del xs, ys
    fits = {}
    for mode, c in [('all', x), ('prior', x[:, :28])]:
        for k, leaves in [(65, 9), (73, 19)]:
            config = dict(
                verbosity=-1,
                learning_rate=0.075,
                num_leaves=leaves,
                min_data_in_leaf=90,
                num_threads=2,
                seed=k,
                lambda_l2=5,
                max_bin=100,
                feature_fraction=0.82,
                deterministic=True,
                force_col_wise=True,
                objective='binary',
            )
            l = lgb.Dataset(c, label=(y > 0).astype(float), weight=np.where(y == 3, 1.7, 1))
            fits[mode, k] = lgb.train(config, l, num_boost_round=110 if mode != 'prior' else 70)
        print(mode, flush=True)
    return fits


def lookups(d, h, a, fits):
    keep = np.zeros(len(a['n']), bool)
    keep[a['g'][h['rows']]] = 1
    rows, use, x = signal(a, h['mask'], keep)
    assert np.array_equal(rows, h['rows'][use])
    scores = {}
    for mode, c in [('all', x), ('prior', x[:, :28])]:
        scores[mode] = np.mean([fits[mode, k].predict(c, raw_score=True, num_threads=2) for k in [65, 73]], axis=0)
    return use, scores['all'], scores['prior']


def shifts(h, use, yes, no):
    v = np.zeros(len(use))
    v[use] = yes - no
    a = np.zeros(len(use))
    a[use] = yes + 3.6 + 0.53 * np.log(h['p'][use])
    return np.column_stack([v, a]).astype('f')


def prediction(h, t):
    old, p = h['old'], h['p']
    delta = 0.5 * np.log(old / p)
    cross = (old <= 10) != (p <= 10)
    offset = np.where(cross, 0.7 * delta.clip(-0.35, 0.65), 0.1 * delta)
    signal = 0.08 * (0.84 * t[:, 0] + 0.16 * t[:, 1])
    return h['z'] + offset + signal


def choose(h, t):
    z = prediction(h, t)
    r = ranks(z, h['n'])
    i = np.flatnonzero(r == 1)
    j = np.flatnonzero(h['r'] == 1)
    restore = (h['r'][i] > 1) & (z[i] - z[j] < 0.015)
    g = h['g']
    move = restore[g] & (r < r[j][g])
    r[move] += 1
    r[j[restore]] = 1
    np.testing.assert_array_equal(r, ranks(-r, h['n']))
    return r


def graph(a, mask):
    g, n, idx, ids, u, p, age = [a[i] for i in ['g', 'n', 'idx', 'ids', 'u', 'p', 'age']]
    ix = idx[mask[g[idx]]]
    m = len(p)
    pairs = []
    for step in (1, 2, 3, 4, 5, 6):
        l, r = ix[:-step], ix[step:]
        v = (ids[l] == ids[r]) & (u[l] == u[r]) & (u[l] >= 0)
        pairs.append((l[v], r[v]))
    l, r = [np.concatenate(k) for k in zip(*pairs)]
    key = g[l] * len(n) + g[r]
    keys, j, q = np.unique(key, return_inverse=True, return_counts=True)
    order = np.argsort(j, kind='stable')
    starts = q.cumsum() - q
    x, y = keys // len(n), keys % len(n)
    i, k = l[order[starts]], r[order[starts]]
    dt = (age[k].astype(float) - age[i]) * 86400
    same = a['q'][i] == a['q'][k]
    city = a['loc'][i] == a['loc'][k]
    lock = (a['hour'][i] >= 0) & (abs((a['hour'][k] - a['hour'][i]) * 3600 - dt) < 10)
    diff = p[r] - p[l]
    stable = np.bincount(j, weights=abs(diff) < 0.003)
    ratio = q / np.minimum(n[x], n[y])
    strength = (
        np.log1p(q)
        + 0.45 * np.log1p(stable)
        + 0.8 * ratio
        + 0.4 * same
        + 0.45 * city
        + lock
        - 0.55 * np.log1p(dt / 75)
    )

    def forward(b):
        o = np.lexsort((-strength, b))
        lookup = np.full(len(n), -1)
        lookup[b[o[::-1]]] = o[::-1]
        return lookup

    nxt = forward(x)
    prev = forward(y)

    def agg(v):
        return np.bincount(j, weights=v)

    def med(v):
        o = np.lexsort((v, j))
        return 0.5 * (v[o[starts + (q - 1) // 2]] + v[o[starts + q // 2]])

    robust = med(diff)
    resid = diff - robust[j]
    slope = med(np.log((p[r] + 0.003) / (p[l] + 0.003)))
    margin = np.maximum.reduceat(resid[order], starts)
    minimum = np.minimum.reduceat(resid[order], starts)
    mad = med(abs(resid))
    both = (prev[y] == np.arange(len(x))) & (nxt[x] == np.arange(len(x)))

    def side(b, src, dst):
        exists = b[g] >= 0
        edge = b[g]
        match = b[g[src]] == j
        other = np.full(m, -1)
        other[src[match]] = dst[match]
        hit = other >= 0

        def value(v):
            return np.where(exists, v[edge], 0)

        def item(v):
            t = np.zeros(m, 'f')
            t[src[match]] = v[match]
            return t

        a1 = np.where(hit, p[other], 0)
        return dict(
            ok=exists,
            hit=hit,
            dt=value(dt),
            strong=value(strength),
            overlap=value(q),
            ratio=value(ratio),
            same=value(same),
            city=value(city),
            lock=value(lock),
            mutual=value(both),
            peer=value(robust),
            mad=value(mad),
            rise=value(agg(diff > 0.01)),
            fade=value(agg(diff < -0.01)),
            stable=value(stable),
            peak=value(margin),
            bottom=value(minimum),
            p2=a1,
            raw=item(diff),
            res=item(resid),
            logres=item(np.log((p[r] + 0.003) / (p[l] + 0.003)) - slope[j]),
            norm=item(resid / (0.002 + mad[j])),
            high=item(resid - margin[j]),
            low=item(resid - minimum[j]),
            rival=item(agg(diff > 0.01)[j] - (diff > 0.01)),
            share=item(resid / (0.003 + agg(abs(resid))[j])),
            doubled=item(agg(abs(diff) < 0.003)[j] - (abs(diff) < 0.003)),
            rank2=np.where(hit, a['x'][other, 12], 0),
            z2=np.where(hit, a['x'][other, 14], 0),
        )

    return side(nxt, l, r), side(prev, r, l)


def blocks(a, mask, keep=None):
    f, b = graph(a, mask)
    idx = np.flatnonzero(mask[a['g']])
    if keep is not None:
        idx = keep
    hit = (f['hit'] | b['hit'])[idx]
    i = idx[hit]
    xs = a['x'][i]
    sides = []
    for w in [f, b]:
        sides.append(np.column_stack([v[i] for v in w.values()]).astype('f'))
    x, y = sides
    extra = np.column_stack(
        [
            x[:, 18] - y[:, 18],
            x[:, 19] - y[:, 19],
            x[:, 20] - y[:, 20],
            x[:, 17] - y[:, 17],
            x[:, 15] - x[:, 18],
            x[:, 11] + x[:, 18],
            x[:, 18] / (0.001 + xs[:, 0]),
            y[:, 18] / (0.001 + xs[:, 0]),
        ]
    )
    return hit, np.column_stack([xs, x, y, extra]).astype('f')


def learn_graph():
    train = []
    for d in [0, 1, 2]:
        a = more(d)
        rng = np.random.default_rng(413 + d)
        for mask in [np.ones(len(a['n']), bool), rng.random(len(a['n'])) < 0.35]:
            hit, x = blocks(a, mask)
            train.append((x, a['y'][mask[a['g']]][hit]))
        print('day', d, flush=True)
    x, y = [np.concatenate(v) for v in zip(*train)]
    fits = {}
    for m, c in [('all', x), ('prior', x[:, :28])]:
        for seed, leaves in [(77, 12), (21, 26)]:
            config = dict(
                verbosity=-1,
                learning_rate=0.065,
                num_leaves=leaves,
                min_data_in_leaf=80,
                num_threads=2,
                seed=seed,
                lambda_l2=3,
                max_bin=128,
                feature_fraction=0.8,
                deterministic=True,
                force_col_wise=True,
                objective='binary',
            )
            ds = lgb.Dataset(c, label=(y > 0).astype(float), weight=np.where(y == 3, 1.6, 1))
            fits[m, seed] = lgb.train(config, ds, num_boost_round=130 if m != 'prior' else 85)
    return fits


def get_graph(h, a, fits):
    hit, x = blocks(a, h['mask'], h['rows'])
    preds = {}
    for m, c in [('all', x), ('prior', x[:, :28])]:
        preds[m] = np.mean([fits[m, i].predict(c, num_threads=2, raw_score=True) for i in [77, 21]], axis=0)
    vals = np.zeros((len(hit), 5), 'f')
    vals[hit, 0] = preds['all'] - preds['prior']
    vals[hit, 1:] = x[:, [29, 46, 47, 49]]
    return vals


def evidence(h, k):
    v, f, raw, res, norm = k.T
    z = h['base']
    flag = (h['p'] == 1) & (h['old'] > 1)
    d = z + 0.5 * np.log(h['p'])
    d = d - (np.add.reduceat(d, h['s']) / h['n'])[h['g']]
    strong = f * (norm > 0.9)
    jump = f * (res > 0.008)
    weak = (d - v) * f * (abs(raw) < 0.01)
    return z + 0.09 * (strong + 0.5 * (weak - jump)) - 0.03 * flag


def balance(h, k, tie=0.03):
    q = evidence(h, k)
    p, b, s, n, g = [h[j] for j in ['p', 'r', 's', 'n', 'g']]
    r = ranks(q, n)
    q += 0.06 * ((p > 20) & (r <= 10))
    q += 0.03 * ((p <= 5) & (r > 5) & (r <= 10))
    order = np.lexsort((-q, g))
    i = order[s + np.minimum(n, 5) - 1]
    j = order[s + np.minimum(n, 6) - 1]
    use = (b[i] > b[j]) & (n > 5) & (q[i] - q[j] < tie)
    q[i[use]], q[j[use]] = q[j[use]], q[i[use]]
    return q


def content(d):
    x = pd.read_parquet(f'.cache/fifteenth/market_{d}.parquet')
    a = 'txt_tri txt_cover txt_num_cover txt_num_conflict txt_fuzzy txt_fuzzy_min txt_translit txt_code_cover txt_unit_cover txt_new txt_orig txt_precision txt_jac txt_order txt_masked txt_match_p sem_cos cross w_rare w_num_extra w_soft_min w_phrase w_rank w_used w_defect w_precision w_accessory w_condition w_authenticity w_audience w_gap w_model w_partial w_num_dist'.split()
    y = pd.read_parquet(f'.cache/step6/features_{d}.parquet', columns=['pctr', *a])
    np.testing.assert_allclose(x.p, y.pctr, atol=0.000001)
    return np.column_stack([x.to_numpy('f'), y[a].to_numpy('f')])


def training(d):
    data = lookup(d)
    m = np.ones(len(data[0]), bool)
    c, n, active, _ = link(data, m)
    take = active.repeat(n)
    n = n[active]
    s = n.cumsum() - n
    y = source(d, ['search_id', 'target']).target.to_numpy()
    q = c['z'][take]
    rep = c['rep'][take]
    x = content(d)
    strong = rep & (q > 0.01)
    strength = np.maximum.reduceat(strong, s)
    pseudo = (strong.astype(float) + 0.3 * (q < -0.02)) * (y > 0)
    return x, n, y, strength, pseudo


def norm24(h, x):
    n, s, g = h['n'], h['s'], h['g']
    u = x - (np.add.reduceat(x, s) / n)[g]
    sd = np.sqrt(np.add.reduceat(u * u, s) / n)
    return u / (sd[g] + 0.12)


def material24(d):
    cols = 'search_id location_id category user_views_7d user_logcat_views_7d user_logcat_median_view_price_7d user_logcat_hours_since_view title pctr'.split()
    if d < 5:
        cols.append('target')
    f = pd.read_parquet(f'.cache/day_{d}.parquet', columns=cols)
    n = sizes(f.search_id)
    s = n.cumsum() - n
    g = np.arange(len(n)).repeat(n)
    y = f.target.to_numpy() if d < 5 else np.zeros(len(f))
    active = np.maximum.reduceat(y, s) > 0 if d < 5 else np.ones(len(n), bool)
    cnt = f.user_logcat_views_7d.fillna(-1).to_numpy()
    idx = np.minimum.reduceat(np.where(cnt == np.maximum.reduceat(cnt, s)[g], np.arange(len(g)), len(g)), s)
    signature = f.iloc[idx].groupby(cols[1:6], sort=False).ngroup().fillna(-1).to_numpy()
    tm = f.user_logcat_hours_since_view.fillna(-1).to_numpy()[idx] * 3600.0
    use = np.flatnonzero((tm > 0) & (signature >= 0))
    order = use[np.lexsort((tm[use], signature[use]))]
    prob = f.pctr.to_numpy().astype(float)

    def norm(x):
        t = x - (np.add.reduceat(x, s) / n)[g]
        return t / np.sqrt((np.add.reduceat(t * t, s) / n)[g] + 0.00001)

    def emb(x):
        vector = HashingVectorizer(
            n_features=524288, ngram_range=(1, 2), token_pattern=r'\w+', dtype=np.float32, alternate_sign=False
        )
        return vector.transform(
            x.fillna('').str.lower().str.replace('ё', 'е').str.replace(r'([а-яa-z])(\d)', r'\1 \2', regex=True)
        )

    title = emb(f.title)
    return n, g, s, signature, tm, order, active, norm(prob), title


def earlier24(h, a):
    n, g, s, key, tm, order, active, p, title = a
    o = order[h['mask'][order]]
    left, right = o[1:], o[:-1]
    keep = (key[left] == key[right]) & (abs(tm[left] - tm[right]) <= 5400) & (tm[left] != tm[right]) & active[left]
    i, j = left[keep], right[keep]
    m = n[i]
    group = np.arange(len(i)).repeat(m)
    u = s[i][group] + np.arange(len(group)) - (m.cumsum() - m)[group]
    r = j[group]
    mat = csr_matrix((p / n[g], (g, np.arange(len(g)))), shape=(len(n), len(g)))
    score = np.asarray(title[u].multiply((mat @ title)[r]).sum(1)).ravel().astype('f')
    rows = np.searchsorted(h['rows'], u)
    np.testing.assert_array_equal(h['rows'][rows], u)
    val = np.zeros(len(h['g']))
    val[rows] = score
    return (val - (np.add.reduceat(val, h['s']) / h['n'])[h['g']]).astype('f').astype(float)


def correction24(h, focus, contact, echo):
    flag = h['flag'][h['g']]
    prior = norm24(h, -0.5 * np.log(h['p']))
    x = norm24(h, focus[h['ix']])
    y = norm24(h, contact[h['ix']])
    return np.choose(flag.clip(0, 2), [0.08 * (x - prior), echo, 0.08 * (y - prior)])


def infer24(d, focus, contact):
    x = content(d)
    f = focus.predict(x, num_threads=2, raw_score=True)
    c = contact.predict(x, num_threads=2, raw_score=True, num_iteration=75)
    return f, c


def train_students(days):
    x, n, y, strength, pseudo = [np.concatenate(t) for t in zip(*(training(d) for d in days))]
    g = np.arange(len(n)).repeat(n)
    models = []
    for name in ['focus', 'contact']:
        config = dict(
            verbosity=-1,
            learning_rate=0.055,
            num_leaves=21,
            min_data_in_leaf=125,
            num_threads=3,
            seed=112,
            lambda_l2=5,
            max_bin=96,
            feature_fraction=0.79,
            deterministic=True,
            force_col_wise=True,
            objective='binary',
        )
        label = (y > 0).astype(float)
        w = np.where(strength[g], 3.0, 1.0) * (1 + 3 * pseudo)
        if name == 'contact':
            label = (y == 3).astype(float)
            w = np.ones(len(y))
            config.update(num_leaves=8, min_data_in_leaf=300)
        model = lgb.train(
            config, lgb.Dataset(x, label=label, weight=w), num_boost_round=165 if name == 'focus' else 75
        )
        models.append(model)
    return models


def inputs(d, base, students):
    return lookup(d), prior14(d), environment(d, base), more(d), infer24(d, *students), material24(d)


def baseline(d, base, models, signals, graphs, batch, mask, key='full'):
    data, prior, env, a, predictions, earlier = batch
    raw = prepare(env, d, base, key)
    r, z, v = rank_all21(raw, d, prior, data, mask, models)
    n = raw['n']
    rows = np.flatnonzero((mask & data[2])[data[1]])
    ix = raw['rows']
    assert len(rows) == len(ix) == len(r)
    h = dict(
        n=n,
        g=raw['g'],
        s=n.cumsum() - n,
        p=prior[ix].astype('i'),
        r=r,
        z=z + v,
        old=raw['a'][:, 3].astype(int),
        flag=raw['flag'],
        rows=rows,
        ix=ix,
        mask=mask,
    )
    t = shifts(h, *lookups(d, h, a, signals))
    z = prediction(h, t)
    first = np.flatnonzero(choose(h, t) == 1)
    z[first] = np.maximum(z[first], np.maximum.reduceat(z, h['s']) + 1e-8)
    h['base'] = z
    h['z'] = balance(h, get_graph(h, a, graphs))
    h['echo'] = correction24(h, *predictions, earlier24(h, earlier))
    return {key: h[key] for key in ['n', 's', 'g', 'p', 'r', 'z', 'flag', 'echo']}


def train():
    models = fit_rank21(holdout21())
    base = fit_final()
    signals = fit_signals([1, 2])
    graphs = learn_graph()
    students = train_students([0, 1, 2, 3])
    return base, models, signals, graphs, students


def main():
    folder.mkdir(exist_ok=True, parents=True)
    base, models, signals, graphs, students = train()
    for d in range(8, 13):
        batch = inputs(d, base, students)
        h = baseline(d, base, models, signals, graphs, batch, np.ones(len(batch[0][0]), bool))
        del batch
        np.savez(folder / f'base{d}.npz', **h)
        print('base', d, flush=True)


if __name__ == '__main__':
    main()

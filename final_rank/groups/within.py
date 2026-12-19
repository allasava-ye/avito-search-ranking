import sys

import numpy as np
import pandas as pd
from common9 import Data, days, eighth, norm, prior, ranks, raw, seventh

from metric import sizes


def shortlist(l):
    d = l.d
    with np.load(seventh / f'outside_{d}.npz') as raw:
        outside = raw['joint114']
    with np.load(seventh / f'shortlist_{d}.npz') as raw:
        quick = raw['2'].mean(1)
        late = raw['8'].mean(1)
    group = np.load(seventh / f'groups/half_{d}.npy')
    forecasts = [norm(x, l.n) for x in [group, quick, outside, late]]
    diff = np.stack(forecasts) - l.z
    agree = np.where(diff.min(0) > 0, diff.min(0), diff.max(0).clip(max=0))
    price = l.labels(1)
    covered = np.bincount(price, weights=(l.p <= 10))[price] > 0
    score = l.z + 0.02 * agree + 0.2 * (diff.mean(0) * ~covered)
    ids = l.sorted(score)
    votes = np.array([ranks(x, l.n) for x in forecasts])
    take = np.flatnonzero((votes[-1] == 1) & (l.p > 20) & ((votes <= 10).sum(0) >= 2))
    idx = l.g[take]
    use = (ids[idx] != take[:, None]).all(1) & (l.n[idx] > 10)
    ids[idx[use], 9] = take[use]
    return ids


def recency(l):
    data = pd.concat(
        [raw(k, 'user_logcat_views_7d user_logcat_hours_since_view') for k in days(l.d)], ignore_index=True
    )
    count = data.user_logcat_views_7d.fillna(0.0).to_numpy()
    hours = data.user_logcat_hours_since_view.fillna(1.0e4).to_numpy()
    mixed = (np.maximum.reduceat(count, l.s) > np.minimum.reduceat(count, l.s))[l.g]
    z = norm(hours, l.n).clip(-2.5, 2.5) * mixed
    group = l.labels()
    return z * (np.bincount(group, weights=(z != 0))[group] > 1)


def leader(l):
    titles = pd.concat([raw(k, 'title').title for k in days(l.d)], ignore_index=True).fillna('')
    key = pd.DataFrame(dict(g=l.g, title=titles)).groupby(['g', 'title'], sort=False).ngroup().to_numpy(dtype='i4')
    count = np.bincount(key)
    mean = (np.bincount(key, weights=l.z) / count.clip(1))[key]
    order = np.lexsort((l.p, key))
    top = order[(count.cumsum() - count)[key]]
    first = top == np.arange(len(l.p))
    return np.where(first, mean - l.z, 0.0)


def neighbors(k):
    with np.load(prior / f'text_{k}.npz') as raw_text:
        t = raw_text['t'].astype('f')
        t -= np.load(prior / 'basis.npz')['mean']
        t /= np.linalg.norm(t, axis=1, keepdims=True).clip(0.00001)
        ix = raw_text['ix']
    x = pd.read_parquet(prior / f'features_{k}.parquet', columns=['price', 'path_missing']).fillna(0.0)
    n = sizes(raw(k).search_id)
    start = n.cumsum() - n
    cost = np.log1p(x.price.to_numpy())
    pattern = norm(x.path_missing, n).clip(-3, 3).astype('f')
    out = np.empty(len(x), dtype='f')
    for length in np.unique(n):
        pos = start[n == length]
        for j in range(0, len(pos), 144):
            idx = pos[j : j + 144, None] + np.arange(length)
            emb = t[ix[idx]]
            sem = np.maximum(0.0, 1.0 - emb @ emb.transpose(0, 2, 1))
            gap = abs(cost[idx][:, :, None] - cost[idx][:, None, :])
            graph = np.exp(-2.5 * sem - 0.6 * gap)
            graph[:, np.arange(length), np.arange(length)] = 0.0
            coef = graph / (graph.sum(-1, keepdims=True) + 0.75)
            u = pattern[idx]
            out[idx] = u * coef.sum(-1) - (coef @ u[:, :, None])[:, :, 0]
    return out.astype('f8')


def attributes(l):
    def take(name, cols):
        parts = [pd.read_parquet(prior / f'{name}_{k}.parquet', columns=cols.split()) for k in days(l.d)]
        return pd.concat(parts, ignore_index=True).fillna(0.0).astype('f8')

    f = take('features', 'w_accessory')
    t = take(
        'tags',
        'matched clash size_hit size_miss year_hit year_miss code_hit code_miss letter_hit letter_miss '
        'number_reach prior_yes prior_no prior_code prior_num seen_yes seen_no seen_num seen_code',
    )
    c = l.labels()
    size = np.bincount(c).clip(1)

    def center(v):
        a = np.asarray(v, dtype='f8')
        avg = (np.bincount(c, weights=a) / size)[c]
        return (a - avg).clip(-2.0, 2.0)

    label = center(t.matched - t.clash - f.w_accessory + 0.35 * t.number_reach)
    linked = center(t.prior_yes - t.prior_no + t.prior_code + 0.4 * t.prior_num)
    seen = center(t.seen_yes - t.seen_no + t.seen_code + 0.4 * t.seen_num)
    numbers = center(
        t.code_hit
        + t.year_hit
        + t.size_hit
        + t.letter_hit
        - t.code_miss
        - t.year_miss
        - t.size_miss
        - t.letter_miss
        + 0.3 * t.number_reach
    )
    return (label + 0.6 * linked + 0.6 * seen + 0.4 * numbers) * (size[c] <= 5)


def route(l, slots, z):
    c = l.labels()
    order = np.lexsort((l.p, -z, c))
    where = c[order]
    counts = np.bincount(c)
    starts = counts.cumsum() - counts
    rows = slots[l.mask]
    key = c[rows]
    take = np.bincount(key, minlength=len(counts))
    keep = np.arange(len(c)) - starts[where] < take[where]
    rows[np.argsort(key, kind='stable')] = order[keep]
    out = slots.copy()
    out[l.mask] = rows
    return out


def refine(l):
    path = np.concatenate([neighbors(k) for k in days(l.d)])
    z = l.z + 0.25 * recency(l) + 0.04 * path + 0.15 * leader(l)
    return route(l, l.sorted(z), z + 0.25 * attributes(l))


if __name__ == '__main__':
    for day in map(int, sys.argv[1:]):
        np.save(seventh / f'v7_{day}.npy', shortlist(Data(day, 7)))
        np.save(eighth / f'v8_{day}.npy', refine(Data(day, 8)))
        print('within', day, flush=True)

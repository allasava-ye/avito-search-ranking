import gc
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer

from final_rank.foundation.common import active, rank, standard
from prepare import cache
from ranking import test_days

folder = cache / 'sixth/text'


def keywords(title):
    title = title.fillna('').str.lower().str.replace('ё', 'е').str.replace('[скрыто]', ' ', regex=False)
    words = HashingVectorizer(token_pattern=r'[а-яa-z]+|[0-9]+', n_features=2**18, ngram_range=(1, 2), dtype=np.float32)
    letters = HashingVectorizer(analyzer='char', ngram_range=(3, 3), n_features=2**15, dtype=np.float32)
    return hstack([words.transform(title), letters.transform(title) * 0.65], format='csr')


def ridge(x, y):
    xt = x.T.tocsr()
    w = np.zeros((x.shape[1], y.shape[1]), dtype='f')
    count = np.ravel(x.multiply(x).sum(axis=0))
    scale = 1 / (count[:, None] + 0.9)
    r = xt @ y
    p = scale * r

    def dot(a, b):
        return np.einsum('ij,ij->j', a, b, dtype='f8')

    v = dot(r, p)
    for _ in range(14):
        ap = xt @ (x @ p) + 0.9 * p
        a = (v / dot(p, ap).clip(1.e-9)).astype('f')
        w += p * a
        r -= ap * a
        z = r * scale
        q = dot(r, z)
        p = z + p * (q / v.clip(1.e-9)).astype('f')
        v = q
    own = (x.multiply(x) @ scale) * 0.7
    return (x @ w - y * own) / (1 - own).clip(0.4)


def build(day):
    raw = pd.read_parquet(cache / f'day_{day}.parquet', columns=['title', 'item_id', 'price', 'category', 'item_age_days'])
    code, _ = pd.factorize(raw.item_id)
    rows = raw.loc[~raw.item_id.duplicated()].reset_index(drop=True)
    price = np.log1p(rows.price).clip(3., 16.)
    base = price.mask(rows.price <= 0).groupby(rows.category).transform('median').fillna(price.median())
    age = np.log1p(rows.item_age_days)
    y = np.column_stack([(price - base).clip(-3, 3).mask(rows.price <= 0, 0), age]).astype('f')
    center = y.mean(axis=0, dtype='f8').astype('f')
    values = ridge(keywords(rows.title), y - center) + center
    values[:, 0] += base.to_numpy()
    values -= np.column_stack([price, age])
    folder.mkdir(exist_ok=True, parents=True)
    np.save(folder / f'market_{day}.npy', values[code])
    print('цены и возраст', day, flush=True)


def inputs(day):
    raw = active(day, 'user_logcat_median_view_price_7d')
    values = np.load(folder / f'market_{day}.npy')[raw.index]
    features = pd.read_parquet(cache / f'step6/features_{day}.parquet', columns=['cross', 'prob_mean'])
    assert len(features) == len(raw)
    blank = raw.user_logcat_median_view_price_7d.isna().to_numpy()
    return values, blank, features.cross.to_numpy(), features.prob_mean.to_numpy()


def replace(start, group, position, order, allowed, signal):
    ix = np.arange(len(group))
    outside = position > 10
    inside = (position >= 6) & (position <= 10)
    best = np.maximum.reduceat(np.where(outside, signal, -np.inf), start)
    worst = np.minimum.reduceat(np.where(inside, signal, np.inf), start)
    keep = allowed & (best - worst > 0.2)
    take = np.minimum.reduceat(np.where(outside & (signal == best[group]), ix, len(ix)), start)[keep]
    drop = np.minimum.reduceat(np.where(inside & (signal == worst[group]), ix, len(ix)), start)[keep]
    assert np.array_equal(group[take], group[drop])
    out = order.copy()
    out[take], out[drop] = order[drop], order[take]
    return out


def refine(day, n, position):
    days = [day] if day < 5 else test_days
    values, blank, text, level = (np.concatenate(part) for part in zip(*(inputs(d) for d in days)))
    score = np.load(cache / f'step5/new_{day}.npy')
    group = np.repeat(np.arange(len(n)), n)
    start = n.cumsum() - n
    missing = np.logical_and.reduceat(blank, start)
    order = np.lexsort((-score, group))
    prior = standard(score[order[start[group] + position - 1]], n)
    cost, age, relevance = (standard(v, n).clip(-4, 4) for v in [*values.T, text])
    adjusted = prior + 0.1 * (cost + 0.5 * age)
    ix = np.flatnonzero(missing[group] & (position >= 2) & (position <= 10))
    source = ix[np.lexsort((position[ix], group[ix]))]
    dest = ix[np.lexsort((position[ix], -adjusted[ix], group[ix]))]
    ordered = position.copy()
    ordered[dest] = position[source]
    signal = prior + 0.1 * (cost + 0.5 * relevance)
    allowed = missing & (level[start] < 0.15)
    out = replace(start, group, position, ordered, allowed, signal)
    assert np.array_equal(rank(-out, n), out)
    assert np.array_equal(position == 1, out == 1)
    return ordered, out


if __name__ == '__main__':
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    for d in map(int, sys.argv[1:]):
        build(d)
        gc.collect()

import os
from functools import lru_cache
from time import monotonic

os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd
import pyarrow as pa
from rapidfuzz import fuzz, process

from lexical import fold, stop
from metric import sizes
from prepare import cache
from ranking import days
from words import part


folder = cache / 'ranking/neighbors'
names = ('cluster weighted_query peer_p pressure peer_budget popular_shape popular_price '
         'seen_product seen_strength').split()


@lru_cache(maxsize=16384)
def tokens(title):
    words = part.findall(title.lower().replace('ё', 'е').replace('[скрыто]', ' '))
    return tuple(sorted(fold(t) for t in words if t not in stop))


def similarity(parts):
    labels = [' '.join(p) for p in parts]
    sim = process.cdist(labels, labels, scorer=fuzz.ratio, workers=1) * .01
    empty = np.array([not p for p in parts])
    sim[empty] = sim[:, empty] = 0
    np.fill_diagonal(sim, 0)
    return sim


def group(query, titles, price, prob, match, precision, budget, watched):
    q = set(tokens(query))
    docs = [tokens(t) for t in titles]
    sim = similarity(docs)
    extra = similarity([tuple(w for w in doc if w not in q) for doc in docs])
    diff = price[:, None] - price
    valid = (price[:, None] > 0) & (price > 0)
    cost = np.exp(-2 * np.abs(diff)) * valid
    link = (.65 * sim ** 3 + .35 * extra ** 3) * (.4 + .6 * cost)
    strength = link.sum(1)
    transition = link / (.1 + strength[:, None])
    popular = (prob - prob.mean()) / max(.003, prob.std())
    quality = np.exp(1.05 * popular.clip(-3, 3) + 2.5 * match + precision)
    quality /= quality.sum()
    peer = (transition @ popular) / (.1 + transition.sum(1))
    pressure = (link * (prob > prob[:, None])).sum(1)
    seen = np.zeros((len(titles), 2), dtype='f')
    if watched.any():
        product = (.65 * sim + .35 * extra) * (.4 + .6 * cost)
        seen[:, 0] = product[:, watched > 0].max(1)
        seen[:, 1] = product @ watched
    return np.column_stack((
        strength, transition @ match, peer, pressure, transition @ budget,
        sim @ quality, cost @ quality - quality * cost.diagonal(), seen
    ))


def build(day):
    fields = ('search_id query title price pctr price_vs_user_logcat_median_7d '
              'user_item_views_7d user_item_hours_since_view').split()
    data = pd.read_parquet(cache / f'day_{day}.parquet', columns=fields)
    lexical = pd.read_parquet(cache / f'v2/text/{day}.parquet', columns=['w_rare', 'w_precision'])
    assert len(lexical) == len(data)
    budget = np.exp(-2 * data.price_vs_user_logcat_median_7d.abs()).fillna(0)
    watched = np.log1p(data.user_item_views_7d.fillna(0)) / (1 + data.user_item_hours_since_view.fillna(0) / 48)
    series = [np.log1p(data.price), data.pctr, lexical.w_rare, lexical.w_precision, budget, watched]
    arrays = [x.to_numpy(dtype='f') for x in series]
    titles = data.title.fillna('').tolist()
    lengths = sizes(data.search_id)
    starts = lengths.cumsum() - lengths
    queries = data['query'].iloc[starts].fillna('').tolist()
    result = np.empty((len(data), len(names)), dtype='f')
    for start, n, query in zip(starts, lengths, queries, strict=True):
        batch = slice(start, start + n)
        result[batch] = group(query, titles[batch], *(a[batch] for a in arrays))
    assert lengths.sum() == len(result) and np.isfinite(result).all()
    return pd.DataFrame(result, columns=['nb_' + c for c in names])


if __name__ == '__main__':
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    folder.mkdir(exist_ok=True, parents=True)
    for day in days:
        start = monotonic()
        result = build(day)
        path = folder / f'{day}.parquet'
        tmp = path.with_suffix('.tmp')
        result.to_parquet(tmp, index=False, compression='zstd')
        tmp.replace(path)
        print(day, result.shape, round(monotonic() - start, 2), flush=True)
        del result

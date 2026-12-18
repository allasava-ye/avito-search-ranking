import re
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow as pa

from metric import sizes
from prepare import cache
from words import word


names = 'common unique extra extra_freq extra_rare number query best mean near gap cheaper'.split()
digit = re.compile(r'\d')


@lru_cache(maxsize=16384)
def split(text):
    return set(word.findall(text.lower().replace('ё', 'е').replace('[скрыто]', ' ')))


def group(query, titles, price):
    n = len(titles)
    q = split(query)
    docs = [split(t) for t in titles]
    vocab = sorted(q.union(*docs))
    pos = {w: i for i, w in enumerate(vocab)}
    x = np.zeros((n, len(vocab)))
    for i, words in enumerate(docs):
        x[i, [pos[w] for w in words]] = 1

    df = x.sum(axis=0)
    freq = (df - 1) / max(n - 1, 1)
    norm = x.sum(axis=1).clip(min=1)
    query_word = np.array([w in q for w in vocab], dtype=bool)
    rest = ~query_word
    codes = np.array([bool(digit.search(w)) for w in vocab], dtype=bool)
    extra = x @ rest
    valid = extra.clip(min=1)
    idf = np.log((n + 1) / (df + 1)) + 1
    match = idf * query_word

    weighted = x * idf
    weighted /= np.linalg.norm(weighted, axis=1, keepdims=True).clip(min=1)
    sim = weighted @ weighted.T
    np.fill_diagonal(sim, 0)
    near = (sim >= .25) & (price > 0) & (price[:, None] > 0)
    weights = near * sim ** 3
    weights /= weights.sum(axis=1, keepdims=True).clip(min=1e-10)
    diff = price[:, None] - price
    gap = (weights * diff).sum(axis=1)
    cheaper = (weights * (diff > 0)).sum(axis=1)
    return np.column_stack((
        (x @ freq) / norm, (x @ (df == 1)) / norm, extra, (x @ (rest * freq)) / valid,
        (x @ (rest & (df == 1))) / valid, (x @ (codes * freq)) / (x @ codes).clip(min=1),
        (x @ match) / max(match.sum(), 1), sim.max(axis=1), sim.sum(axis=1) / max(n - 1, 1),
        near.sum(axis=1), gap, cheaper
    ))


def build(frame):
    out = np.empty((len(frame), len(names)), dtype=np.float32)
    prices = np.log1p(frame.price.to_numpy())
    titles = frame.title.fillna('').tolist()
    queries = frame['query'].fillna('').tolist()
    start = 0
    for length in sizes(frame.search_id):
        end = start + length
        out[start:end] = group(queries[start], titles[start:end], prices[start:end])
        start = end
    return pd.DataFrame(out, columns=['local_' + key for key in names])


if __name__ == '__main__':
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    for day in [0, 2, 1, 3, 4, *range(8, 13)]:
        df = pd.read_parquet(cache / f'day_{day}.parquet', columns=['search_id', 'query', 'title', 'price'])
        features = build(df)
        path = cache / f'local_{day}.parquet'
        tmp = path.with_suffix('.tmp')
        features.to_parquet(tmp, compression='zstd', index=False)
        tmp.replace(path)
        print(day, features.shape, flush=True)

import numpy as np
import pandas as pd

from metric import ideal, sizes
from prepare import cache


def rank(scores, n):
    g = np.repeat(np.arange(len(n)), n)
    order = np.lexsort((-scores, g))
    pos = np.empty_like(order)
    pos[order] = np.arange(len(order)) - np.repeat(n.cumsum() - n, n) + 1
    return pos


def standard(v, n):
    g = np.repeat(np.arange(len(n)), n)
    start = n.cumsum() - n
    v = np.nan_to_num(np.asarray(v, dtype='f8'))
    v = v - (np.add.reduceat(v, start) / n)[g]
    return v / np.maximum(1e-6, np.sqrt(np.add.reduceat(v * v, start) / n))[g]


def read(day, names):
    return pd.read_parquet(cache / f'day_{day}.parquet', columns=names.split())


def active(day, extra=''):
    r = read(day, 'search_id item_id ' + extra + (' target' if day < 5 else ''))
    if day < 5:
        r = r.loc[r.groupby('search_id', sort=False).target.transform('max') > 0]
    return r

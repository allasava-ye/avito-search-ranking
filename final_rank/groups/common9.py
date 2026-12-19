import numpy as np
import pandas as pd
import pyarrow as pa

from metric import discount, ideal, sizes
from prepare import cache

seventh = cache / 'step7'
eighth = cache / 'step8'
oldroot = eighth
root = cache / 'step9'
prior = cache / 'step6'
pa.set_cpu_count(1)
pa.set_io_thread_count(1)


def days(d):
    return [d] if d < 5 else list(range(8, 13))


def train_days(d):
    return list(range(d - 1 if d < 5 else 5))


def raw(d, extra='', all_rows=False):
    keys = ['search_id', 'item_id', *extra.split()]
    if d < 5:
        keys.append('target')
    a = pd.read_parquet(cache / f'day_{d}.parquet', columns=keys)
    if d < 5 and not all_rows:
        a = a.loc[a.groupby('search_id', sort=False).target.transform('max') > 0]
    return a


def norm(v, n):
    x = np.nan_to_num(np.asarray(v, dtype='f8'))
    s = np.cumsum(n) - n
    g = np.repeat(np.arange(len(n)), n)
    x = x - (np.add.reduceat(x, s) / n)[g]
    return x / np.sqrt(np.add.reduceat(x * x, s) / n)[g].clip(0.000001)


def ranks(x, n):
    s = np.cumsum(n) - n
    g = np.repeat(np.arange(len(n)), n)
    r = np.empty(len(g), dtype='i4')
    r[np.lexsort((-x, g))] = np.arange(len(g)) - s[g] + 1
    return r


def partition(k):
    return np.load(eighth / f'seg_{k}.npy')


def groups(g, a):
    return g.astype('i4') * (int(a.max()) + 1) + a


class Data:
    def __init__(self, d, step=9):
        self.d = d
        self.f = pd.concat([raw(k, 'query pctr') for k in days(d)], ignore_index=True)
        self.n = sizes(self.f.search_id)
        self.s = np.cumsum(self.n) - self.n
        self.g = np.repeat(np.arange(len(self.n), dtype='i4'), self.n)
        self.mask = np.arange(10)[None, :] < self.n[:, None]
        self.loc = self.s[:, None] + np.minimum(np.arange(10), self.n[:, None] - 1)
        self.q = (
            self.f['query']
            .iloc[self.s]
            .fillna('')
            .str.lower()
            .str.replace('ё', 'е')
            .str.split()
            .str.join(' ')
            .to_numpy()
        )
        if d < 5:
            self.y = self.f.target.to_numpy()
            self.u = self.y / ideal(self.y, self.n)[self.g]
        self.seg = np.concatenate([partition(k) for k in days(d)])
        original = np.load(cache / f'step5/new_{d}.npy')
        self.p = ranks(original, self.n)
        self.update(prior / f'final_{d}.npy')
        if step >= 8:
            self.update(seventh / f'v7_{d}.npy')
        order = np.lexsort((-original, self.g))
        self.z = norm(original[order][self.s[self.g] + self.p - 1], self.n)
        if step >= 9:
            self.seven, self.p7, self.z7 = self.old, self.p, self.z
            self.update(eighth / f'v8_{d}.npy')
            order = np.lexsort((self.p7, self.g))
            self.z = self.z7[order][self.s[self.g] + self.p - 1]
        self.oldscore = -self.p.astype('f8')
        if d < 5:
            self.base = self.score(self.old)

    def update(self, path):
        self.old = np.load(path)
        pos = self.p + 10
        pos[self.old[self.mask]] = np.broadcast_to(np.arange(1, 11), self.mask.shape)[self.mask]
        self.p = ranks(-pos, self.n)

    def labels(self, j=0):
        return groups(self.g, self.seg[:, j])

    def sorted(self, v):
        assert np.isfinite(v).all() and len(v) == len(self.f)
        return np.lexsort((-v, self.g))[self.loc]

    def score(self, ids):
        return (self.u[ids] * self.mask) @ discount

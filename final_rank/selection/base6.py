import numpy as np
import pandas as pd
import pyarrow as pa
from common import active, rank, standard
from scipy.optimize import brentq

from metric import ideal, sizes
from prepare import cache

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
root = cache / 'step6'
root.mkdir(exist_ok=True, parents=True)


def norm_query(values):
    return values.fillna('').str.lower().str.replace('ё', 'е').str.split().str.join(' ')


def file(d, tag='proxy'):
    return root / f'{tag}_{d}.npy'


def dayparts(d):
    return [d] if d < 5 else list(range(8, 13))


def history(d):
    return range(d - 1 if d < 5 else 5)


class Batch:
    def __init__(self, d):
        self.day = d
        f = pd.concat([active(k) for k in dayparts(d)], ignore_index=True)
        n = sizes(f.search_id)
        self.n = n
        self.s = n.cumsum() - n
        self.g = np.repeat(np.arange(len(n), dtype='i4'), n)
        self.valid = np.arange(10)[None, :] < n[:, None]
        loc = self.s[:, None] + np.minimum(np.arange(10), n[:, None] - 1)
        source = file(d) if d < 2 else cache / f'step5/new_{d}.npy'
        self.b = np.load(source).astype('f8')
        assert len(self.b) == len(f) == n.sum() and np.isfinite(self.b).all()
        self.z = standard(self.b, n)
        self.p = rank(self.b, n)
        self.old = np.lexsort((self.p, self.g))[loc]
        if d < 5:
            y = f.target.to_numpy()
            self.u = y / ideal(y, n)[self.g]


def expected(batch):
    def compute(c):
        soft = np.exp(np.clip(c * batch.z, -9, 9))
        return soft / np.add.reduceat(soft, batch.s)[batch.g].clip(1.0e-6)

    mass = np.add.reduceat(batch.u, batch.s)[batch.g]

    def objective(c):
        return batch.z @ (compute(c) * mass - batch.u)

    try:
        optimum = brentq(objective, 0.001, 4)
    except ValueError:
        optimum = 0.5
    p = compute(optimum)
    return batch.u - p * mass, p, p * mass

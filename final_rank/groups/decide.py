import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from common9 import Data, root, train_days
from strategy import intent
from within import route

from prepare import cache


def repeats(l):
    items = pa.array(l.f.item_id, type=pa.string())
    if isinstance(items, pa.ChunkedArray):
        items = items.combine_chunks()
    past = np.zeros(len(items), dtype=bool)
    for k in train_days(l.d):
        known = (
            pq.read_table(cache / f'day_{k}.parquet', columns=['item_id'], use_threads=False)
            .column(0)
            .combine_chunks()
            .cast(pa.string())
        )
        past |= pc.is_in(items, value_set=known).to_numpy(zero_copy_only=False)
    return past


def center(v, c):
    size = np.bincount(c).clip(1)
    w = v - (np.bincount(c, weights=v) / size)[c]
    sd = np.sqrt(np.bincount(c, weights=w * w) / size)[c]
    return (w / sd.clip(0.00001)).clip(-2.5, 2.5)


def first(l, ids, z):
    c = l.labels()
    allowed = c == c[ids[:, 0]][l.g]
    peak = np.maximum.reduceat(np.where(allowed, z, -np.inf), l.s)
    winner = np.minimum.reduceat(np.where(allowed & (z == peak[l.g]), np.arange(len(c)), len(c)), l.s)
    out = ids.copy()
    row, col = np.where((ids == winner[:, None]) & l.mask)
    out[row, col] = ids[row, 0]
    out[:, 0] = winner
    return out


def select(l):
    context = l.z + 0.25 * intent(l)
    repeat = center(-repeats(l).astype('f8'), l.labels())
    z = context + 0.06 * repeat
    ids = route(l, l.sorted(context), z)
    extra = 0.0
    with np.load(root / f'contrast_{l.d}.npz') as raw:
        for stage, weight in [('2', 0.25), ('4', 0.5), ('7', 0.25)]:
            pred = raw[stage].astype('f8')
            extra += weight * (pred[:, 0] + pred[:, 3] - l.z)
    return first(l, ids, z + 0.15 * extra)


if __name__ == '__main__':
    for day in map(int, sys.argv[1:]):
        data = Data(day)
        ids = select(data)
        np.save(root / f'v9_{day}.npy', ids)
        if day < 5:
            print('v9', day, data.score(ids).mean(), flush=True)

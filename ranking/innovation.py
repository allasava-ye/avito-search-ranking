import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from metric import sizes
from prepare import cache
from ranking import days


folder = cache / 'ranking/innovation'
fields = 'search_id item_id item_age_days pctr query location_id'.split()


def read(day, queries):
    a = pq.read_table(cache / f'day_{day}.parquet', columns=fields, use_threads=False)
    item = a['item_id'].combine_chunks()
    d = a.drop(['item_id']).to_pandas(use_threads=False)
    n = sizes(d.search_id)
    g = np.repeat(np.arange(len(n), dtype='i4'), n)
    q, values = pd.factorize(d['query'].fillna(''))
    code = np.array([queries.setdefault(v, len(queries)) for v in values], dtype='i4')
    p = d.pctr
    gp = p.groupby(g, sort=False)
    sd = gp.transform('std').fillna(0)
    z = ((p - gp.transform('mean')) / sd.clip(lower=.005)).clip(-4, 4)
    data = pd.DataFrame(dict(query=code[q], loc=d.location_id.to_numpy('i4'),
                             p=(p * 1e5).round().astype('i4'), z=z.astype('f')))
    return item, data, d.item_age_days.to_numpy(), g


def prefix(keys, age, size):
    order = np.lexsort((age, *keys))
    same = np.ones(len(order), dtype=bool)
    same[0] = False
    for v in keys:
        same[1:] &= v[order[1:]] == v[order[:-1]]
    ix = np.arange(len(order), dtype='i4')
    pos = np.empty_like(ix)
    pos[order] = ix
    here = pos[:size]
    start = np.maximum.accumulate(np.where(same, 0, ix))[here]
    same[1:] &= age[order[1:]] == age[order[:-1]]
    end = np.maximum.accumulate(np.where(same, 0, ix))[here]
    count = end - start

    def total(v):
        sums = np.r_[0., np.cumsum(v[order], dtype='f8')]
        return sums[end] - sums[start]

    return count, total


def align(g, old, now):
    valid = np.isfinite(old)
    group = g[valid]
    x = old[valid]
    y = now[valid]

    def peers(v):
        return np.bincount(group, weights=v)[group] - v

    n = peers(np.ones(len(x)))
    sx, sy = peers(x), peers(y)
    denom = n + 1
    slope = (peers(x * y) - sx * sy / denom + 3) / (peers(x * x) - sx * sx / denom + 3)
    residual = y - sy / denom - slope * (x - sx / denom)
    shift = pd.Series(y).groupby(group).rank() - pd.Series(x).groupby(group).rank()

    def expand(v):
        out = np.full(len(old), np.nan, dtype='f')
        out[valid] = v
        return out

    return expand(residual), expand(shift / denom), expand(n)


def build(item, current, age, g, history):
    enc = item.dictionary_encode()
    parts, codes = [current], [enc.indices.to_numpy()]
    for ids, data in history:
        idx = pc.index_in(ids, value_set=enc.dictionary).fill_null(-1).to_numpy()
        keep = np.flatnonzero(idx >= 0)
        parts.append(data.iloc[keep])
        codes.append(idx[keep])
    a = pd.concat(parts, ignore_index=True)
    key = np.concatenate(codes)
    m = len(current)
    assert age.min() >= 0
    age = np.r_[age, np.full(len(a) - m, -1.)]
    z = a.z.to_numpy(dtype='f8')
    p = a.p.to_numpy()
    count, total = prefix([key], age, m)
    n = np.where(count > 0, count, np.nan)
    base = total(z) / n
    spread = np.sqrt(np.maximum(0, total(z ** 2) / n - base ** 2))
    peers, flips, support = align(g, base, z[:m])
    local, sums = prefix([key, a['query'].to_numpy(), a['loc'].to_numpy()], age, m)
    k = np.where(local > 0, local, np.nan)
    drift = p[:m] - sums(p) / k
    delta = pd.Series(drift)
    med = delta.groupby(g).transform('median')
    centered = delta - med
    mad = centered.abs().groupby(g).transform('median')
    prior = np.bincount(key[m:], minlength=len(enc.dictionary))[key[:m]]
    exact, _ = prefix([key, p], age, m)
    output = dict(count=count, prior=prior, base=base, sd=np.where(count > 1, spread, np.nan),
                  delta=z[:m] - base, lift=peers, flips=flips, peers=support, local=local,
                  local_z=z[:m] - sums(z) / k, drift=drift / 1e5, offset=centered / 1e5,
                  shock=centered / (10 + mad), exact=exact / n,
                  other=z[:m] - (total(z) - sums(z)) / np.where(count > local, count - local, np.nan))
    return pd.DataFrame(output, dtype='f').add_prefix('inn_')


def bonus(x, threshold=.05):
    seen = x.inn_prior.gt(0).to_numpy('f')
    stable = x.inn_delta.abs().lt(threshold).to_numpy('f')
    return .15 * (seen - stable)


def run():
    queries, history = {}, []
    folder.mkdir(exist_ok=True, parents=True)
    for day in days:
        item, current, age, g = read(day, queries)
        path = folder / f'{day}.parquet'
        x = build(item, current, age, g, history)
        assert current.index.equals(x.index) and not np.isinf(x.to_numpy()).any()
        assert (x.inn_count >= x.inn_local).all() and (x.inn_count >= x.inn_prior).all()
        tmp = path.with_suffix('.tmp')
        x.to_parquet(tmp, index=False, compression='zstd')
        assert pd.read_parquet(tmp).equals(x)
        tmp.replace(path)
        history.append((item, current))
        print(day, x.shape, round(x.inn_count.gt(0).mean(), 4), flush=True)
        del x


if __name__ == '__main__':
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    run()

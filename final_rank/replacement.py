import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.special import expit

from final_rank.duels import (
    Slate,
    baseline,
    features,
    folder,
    predict,
    read,
    train_pairs,
)
from final_rank.foundation.common import rank, standard
from final_rank.pair_features import ids, raw_features
from metric import discount, sizes
from prepare import cache, keys
from ranking import test_days


def candidates(day):
    if day < 5:
        return read(day)[keys + ['query', 'target']]
    return pd.concat(
        [pd.read_parquet(cache / f'day_{d}.parquet', columns=keys) for d in test_days], ignore_index=True
    )


def previous(day, n):
    start, group = ids(n)
    scores = np.load(cache / f'step5/new_{day}.npy')
    order = np.lexsort((-scores, group))
    pos = rank(scores, n)
    mask = np.arange(10) < n[:, None]
    for stage in ['step6/final', 'step7/v7', 'step8/v8', 'step9/v9']:
        top = np.load(cache / f'{stage}_{day}.npy')
        assert top.shape == mask.shape and (group[top[mask]] == np.nonzero(mask)[0]).all()
        pos += 10
        pos[top[mask]] = np.nonzero(mask)[1] + 1
        pos = rank(-pos, n)
        assert np.array_equal(pos[top[mask]], np.nonzero(mask)[1] + 1)
    return pos, scores[order[start[group] + pos - 1]]


def engagement(items, days):
    codes = pa.array(items.to_numpy(), type=pa.string()).dictionary_encode()
    counts = np.zeros((len(codes.dictionary), 3))
    for day in days:
        table = pq.read_table(cache / f'day_{day}.parquet', columns=keys + ['target'])
        group = table['search_id'].combine_chunks().dictionary_encode().indices.to_numpy()
        action = table['target'].to_numpy() > 0
        active = np.bincount(group, weights=action)[group] > 0
        index = (
            pc.index_in(table['item_id'].combine_chunks().cast(pa.string()), value_set=codes.dictionary)
            .fill_null(-1)
            .to_numpy()
        )
        keep = index >= 0
        for col, value in enumerate([np.ones(len(index)), active, action]):
            counts[:, col] += np.bincount(index[keep], weights=value[keep], minlength=len(counts))
    views, active, clicks = counts[codes.indices.to_numpy()].T
    return 2 * (clicks - 0.06 * active) / (views + 1)


def changes(data, model, models, pos, signal):
    slate = Slate(data, predict(model, data['x']))
    order = np.lexsort((pos, slate.g))
    i = np.repeat(np.flatnonzero((pos > 10) & (pos <= 20)), 10)
    j = order[slate.s[slate.g[i]] + np.arange(len(i)) % 10]
    margin = 0.45 * np.log(pos[j] / pos[i]) + signal[i] - signal[j]
    ok = margin > 0
    i, j = i[ok], j[ok]
    if not len(i):
        return i, j
    size, risk = models
    reverse = slate.pair_x(j, i)
    stake = np.exp(predict(size, slate.pair_x(i, j))) + np.exp(predict(size, reverse))
    gain = discount[pos[j] - 1] * stake * np.tanh(0.5 * margin[ok])
    loss = expit(predict(risk, reverse))
    group = slate.g[i]
    order = np.lexsort((-pos[j], pos[i], -gain, group))
    best = order[np.r_[True, np.diff(group[order]) != 0]]
    use = best[gain[best] > 0.02 * loss[best]]
    return i[use], j[use]


def choose(day, frame, pos):
    days = range(day - 1) if day < 5 else range(5)
    models = train_pairs(days)
    model = baseline(days)
    signal = engagement(frame.item_id, days)
    offset = 0
    swaps = []
    for d in [day] if day < 5 else test_days:
        data = features(d)[0] if d < 5 else raw_features(read(d))
        stop = offset + len(data['x'])
        assert np.array_equal(data['n'], sizes(frame.search_id.iloc[offset:stop]))
        take, drop = changes(data, model, models, pos[offset:stop], signal[offset:stop])
        swaps.append((take + offset, drop + offset))
        offset = stop
        del data
        print('день', d, 'замен', len(take), flush=True)
    assert offset == len(frame)
    return [np.concatenate(part) for part in zip(*swaps)]


def rerank(day, frame, cached=False):
    folder.mkdir(exist_ok=True)
    n = sizes(frame.search_id)
    pos, score = previous(day, n)
    path = folder / f'changes_{day}.npz'
    if cached and path.exists():
        with np.load(path) as arrays:
            take, drop = arrays['take'], arrays['drop']
    else:
        take, drop = choose(day, frame, pos)
        np.savez(path, take=take, drop=drop)
    base = np.load(cache / f'step4/candidate_{day}.npy')
    value = 0.8 * standard(score, n) + 0.2 * standard(base, n).clip(-4, 4)
    start, group = ids(n)
    order = np.lexsort((pos, -value, pos > 10, group))
    inside = pos[order] <= 10
    result = pos.copy()
    result[order[inside]] = (np.arange(len(order)) - start[group] + 1)[inside]
    assert (group[take] == group[drop]).all() and len(np.unique(group[take])) == len(take)
    assert ((pos[take] > 10) & (pos[take] <= 20) & (pos[drop] <= 10)).all()
    result[take], result[drop] = result[drop], result[take]
    assert np.array_equal(rank(-result, n), result)
    return pos, result

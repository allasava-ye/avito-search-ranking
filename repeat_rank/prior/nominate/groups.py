import numpy as np
import pandas as pd

from final_rank.foundation.common import rank, standard
from prepare import cache
from ranking import test_days


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(.01)


def graph(x, delta, angle, scale):
    sim = x @ x.transpose(0, 2, 1)
    k = np.exp(-angle * np.maximum(0, 1 - sim) - scale * delta).astype('f')
    k *= ~np.eye(x.shape[1], dtype=bool)
    return k, k / (.4 + k.sum(-1, keepdims=True))


def neighbors(days, n, position):
    columns = 'category price user_item_views_7d path_missing user_logcat_hours_since_view'.split()
    data = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=columns)
                      for d in days], ignore_index=True)
    start = n.cumsum() - n
    price = np.log1p(data.price.fillna(0).to_numpy('f'))
    history = data.user_logcat_hours_since_view.fillna(200).to_numpy()
    signals = np.stack([standard(history, n), standard(data.path_missing.fillna(0), n)], axis=1)
    signals = signals.clip(-4, 4).astype('f')
    category = data.category.to_numpy()[start]
    seen = np.maximum.reduceat(data.user_item_views_7d.fillna(0).to_numpy(), start) > 0
    values = np.zeros((4, len(price)), dtype='f')
    with np.load(cache / 'step6/basis.npz') as basis:
        transform = basis['axes'][:, :96] * basis['scales'][:96]
        mean = basis['mean']
    offset = 0
    for d in days:
        with np.load(cache / f'step6/text_{d}.npz') as text:
            title = unit((text['t'].astype('f') - mean) @ transform)
            query = unit((text['q'].astype('f') - mean) @ transform)
            index = text['ix']
        count = n[offset:offset + len(query)]
        assert count.sum() == len(index)
        for size in np.unique(count[count > 10]):
            rows = np.flatnonzero(count == size) + offset
            for j in range(0, len(rows), 128):
                h = rows[j:j + 128]
                ix = start[h, None] + np.arange(size)
                x = title[index[ix - start[offset]]]
                delta = np.abs(price[ix][:, :, None] - price[ix][:, None, :])
                q = query[h - offset, None]
                orth = unit(x - (x * q).sum(-1, keepdims=True) * q)
                _, weights = graph(orth, delta, 3.1, 1.1)
                values[1, ix] = (weights @ signals[ix])[:, :, 1]
                centered = unit(x - x.mean(1, keepdims=True))
                pairs, weights = graph(centered, delta, 3.3, 1.4)
                values[0, ix] = pairs.max(-1)
                values[2, ix] = (weights * (position[ix] <= 3)[:, None, :]).sum(-1)
                values[3, ix] = (weights @ signals[ix])[:, :, 0]
        offset += len(query)
    assert offset == len(n)
    return category, seen, [standard(x, n).clip(-4, 4) for x in values]


def select(day, n, position, weight=1., margin=1.):
    days = [day] if day < 5 else test_days
    category, seen, signals = neighbors(days, n, position)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    index = np.arange(len(position))
    raw = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = raw[np.lexsort((-raw, group))[start[group] + position - 1]]
    last = start[:, None] + np.minimum(np.arange(5, 10), n[:, None] - 1)
    lower = np.lexsort((position, group))[last]
    used = n <= 10
    result = position.copy()
    rules = [
        (category == 10, -.10, .10),
        (category == 27, -.15, .10),
        ((category != 10) & seen, .45, .50),
        (category != 10, .10, .10),
    ]
    for signal, (eligible, scale, threshold) in zip(signals, rules):
        value = base + weight * scale * signal
        high = np.maximum.reduceat(np.where(position > 10, value, -np.inf), start)
        winner = (position > 10) & (value == high[group])
        take = np.minimum.reduceat(np.where(winner, index, len(index) - 1), start)
        drop = lower[np.arange(len(n)), value[lower].argmin(1)]
        chosen = eligible & ~used & (high - value[drop] > margin * threshold)
        i, j = take[chosen], drop[chosen]
        result[i], result[j] = position[j], position[i]
        used |= chosen
    assert np.array_equal(rank(-result, n), result)
    return result

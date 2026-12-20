import numpy as np
import pandas as pd

from final_rank.foundation.common import rank, standard
from nominate.groups import unit
from prepare import cache
from ranking import test_days


def context(day, n, position):
    days = [day] if day < 5 else test_days
    cols = 'sem_cos cross txt_tri txt_fuzzy txt_num_cover txt_num_conflict w_precision'
    more = 'price_vs_user_logcat_median_7d price age pctr user_logcat_views_7d user_item_views_7d'
    raw = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=(cols + ' ' + more).split())
                     for d in days], ignore_index=True)
    s = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    idx = np.lexsort((position, g))

    def col(k):
        return raw[k].fillna(0.).to_numpy('f')

    def z(v):
        return standard(v, n).clip(-4, 4).astype('f')

    price = np.log1p(col('price'))
    age = np.log1p(col('age'))
    budget = -abs(col('price_vs_user_logcat_median_7d'))
    vote = z(np.load(cache / f'step5/new_{day}.npy'))
    conf = vote[np.lexsort((-vote, g))[s[g] + position - 1]]
    query = np.column_stack([z(col(k)) for k in cols.split()] + [z(budget), z(price), z(age), z(col('pctr'))])
    joint = np.zeros(len(g), dtype='f')
    for k in range(6):
        joint += np.load(cache / f'thirteenth/joint_{k}_{day}.npy', mmap_mode='r')[:, 6].astype('f')
    weight = np.exp(.5 * z(joint))
    with np.load(cache / 'step6/basis.npz') as basis:
        transform = basis['axes'][:, :96] * basis['scales'][:96]
        center = basis['mean']
    offset = 0
    signal = np.zeros_like(vote)
    traffic = np.zeros_like(vote)
    history = np.maximum.reduceat(col('user_item_views_7d') + col('user_logcat_views_7d'), s) > 0
    for d in days:
        with np.load(cache / f'step6/text_{d}.npz') as text:
            title = unit((text['t'].astype('f') - center) @ transform)
            q = unit((text['q'].astype('f') - center) @ transform)
            index = text['ix']
        count = n[offset:offset + len(q)]
        assert count.sum() == len(index)
        for size in np.unique(count[count > 10]):
            rows = np.flatnonzero(count == size) + offset
            for j in range(0, len(rows), 80):
                h = rows[j:j + 80]
                ix = idx[s[h, None] + np.arange(size)]
                f = title[index[ix - s[offset]]]
                qr = q[h - offset, None]
                x = unit(f - (f * qr).sum(-1, keepdims=True) * qr)
                sim = np.maximum(0., 1 - x @ x.transpose(0, 2, 1))
                cost = abs(price[ix][:, :, None] - price[ix][:, None, :])
                support = np.exp(-2 * cost - .25 * sim) * ~np.eye(size, dtype=bool)[None]
                traffic[ix] = np.log1p(support.sum(-1))
                emb = query[ix]
                gap = np.mean((emb[:, :, None, :] - emb[:, None, :, :]) ** 2, -1)
                kernel = np.exp(-.7 * gap - .25 * sim)
                front = kernel[:, :, :10]
                nearest = np.partition(front, -2, axis=2)[:, :, -2:]
                gain = (kernel - nearest[:, :, 1:]).clip(min=0.)
                gain[:, :, :10] = (front - nearest[:, :, :1]).clip(min=0.)
                signal[ix] = np.log(.1 + (weight[ix][:, :, None] * gain).sum(1))
        offset += len(count)
    assert offset == len(n)
    return conf, z(signal), rank(vote, n), history, z(traffic)


def select(n, position, inputs, scale=.11, margin=.225):
    conf, signal, old, history, traffic = inputs
    s = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    idx = np.lexsort((position, g))
    value = conf + scale * signal
    eligible = (position > 10) & (old > 10)
    best = np.maximum.reduceat(np.where(eligible, value, -np.inf), s)
    target = idx[s + np.minimum(9, n - 1)]
    move = best > value[target] + margin
    winner = eligible & (value == best[g])
    source = np.minimum.reduceat(np.where(winner, position, 101), s)
    i = idx[s[move] + source[move] - 1]
    j = target[move]
    result = position.copy()
    result[i], result[j] = position[j], position[i]
    local = np.where(history[g], .2 * signal, .4 * traffic)
    value = conf + scale / .11 * local
    eligible = (position > 20) & (old > 10)
    removable = (position >= 6) & (position <= 10) & (position == old)
    high = np.maximum.reduceat(np.where(eligible, value, -np.inf), s)
    low = np.minimum.reduceat(np.where(removable, value, np.inf), s)
    take = ~move & (high - low > np.where(history, 0., .2) + margin - .225)
    winner = eligible & (value == high[g])
    loser = removable & (value == low[g])
    source = np.minimum.reduceat(np.where(winner, position, 101), s)
    target = np.minimum.reduceat(np.where(loser, position, 101), s)
    i = idx[s[take] + source[take] - 1]
    j = idx[s[take] + target[take] - 1]
    result[i], result[j] = position[j], position[i]
    return result


def apply(day, n, position):
    return select(n, position, context(day, n, position))

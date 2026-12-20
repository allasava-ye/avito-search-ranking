import numpy as np
import pandas as pd

from final_rank.foundation.common import active, rank, standard
from joint import minimum, slate
from leader.common import indices
from prepare import cache
from ranking import test_days

folder = cache / 'thirteenth'


def context(day, n, position):
    days = [day] if day < 5 else test_days
    columns = 'price pctr item_age_days user_item_views_7d user_logcat_views_7d'
    frame = pd.concat([active(d, columns) for d in days], ignore_index=True)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    top = indices(n, position)
    raw = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = raw[np.lexsort((-raw, group))[start[group] + position - 1]]
    seen = np.maximum.reduceat(frame.user_item_views_7d.fillna(0).to_numpy(), start) > 0
    known = np.maximum.reduceat(frame.user_logcat_views_7d.fillna(0).to_numpy(), start) > 0
    hot = np.add.reduceat(frame.pctr.to_numpy(), start) / n > .15
    flat = base[top[:, 0]] - base[top[:, 4]] < 1.
    masks = (~seen & ~known, ~hot, hot, n > 0, n < 35, flat, known & ~seen)
    previous = np.load(cache / f'eighth/learner/scout_3_{day}.npy')[:, 0]
    return start, group, top, base, masks, previous, frame


def scores(day, n, data, seeds=range(6)):
    start, group, top, base, masks, previous, frame = data

    def norm(x):
        return standard(x, n).clip(-4, 4).astype('f')

    z = np.zeros((len(base), 6), dtype='f')
    for k in seeds:
        path = folder / f'joint_{k}_{day}.npy'
        z += np.load(path, mmap_mode='r')[:, [2, 3, 4, 5, 6, 0]].astype('f')
    z /= len(seeds)
    click, contact, front, deep, missing, recall = [norm(x) for x in z.T]
    fresh = norm(-np.log1p(frame.item_age_days))
    cheap = norm(-np.log1p(frame.price))
    recent = norm(missing + .35 * fresh - .65 * norm(previous))
    price = norm(contact + .4 * cheap - .65 * norm(previous))
    values = [recent, deep, price, price, norm(click - front), norm(front - contact), norm(deep - front)]
    return values, recall


def shortlist(n, position, data, values, scale=1., shift=0.):
    start, group, top, base, masks, _, _ = data
    valid = np.arange(5) < n[:, None]
    row = np.arange(len(n))
    ids = np.arange(len(position))
    result = position.copy()
    used = np.zeros(len(n), bool)
    rules = [(11, .2, 0., -1.), (11, .8, .4, 0.), (11, .2, 0., -1.), (6, .2, 0., -1.),
             (6, .45, .1, None), (6, .2, .15, None), (6, .2, .15, None)]
    for mask, value, (first, weight, margin, limit) in zip(masks, values, rules):
        score = base + weight * scale * value
        pool = (position >= first) & (position <= (10 if first == 6 else 100))
        best = np.maximum.reduceat(np.where(pool, score, -np.inf), start)
        winner = np.minimum.reduceat(np.where(pool & (score == best[group]), ids, len(ids)), start)
        winner = winner.clip(max=len(ids) - 1)
        core = np.where(valid, score[top], np.inf)
        loser = top[row, 1 + core[:, 1:].argmin(1)]
        take = ~used & mask & (n >= first) & (best > score[loser] + margin + shift)
        if limit is not None:
            take &= value[loser] < limit
        if first == 6 and weight == .45:
            take &= value[winner] > 1.5
        a, b = winner[take], loser[take]
        result[a], result[b] = position[b], position[a]
        used |= take
    return result


def merge(n, position, *changes):
    group = np.repeat(np.arange(len(n)), n)
    order = np.lexsort((position, group))
    start = n.cumsum() - n
    result = position.copy()
    for change in changes:
        a = np.flatnonzero(change < position)
        b = order[start[group[a]] + change[a] - 1]
        free = (position[a] == result[a]) & (position[b] == result[b])
        result[a[free]], result[b[free]] = position[b[free]], position[a[free]]
    return result


def prepare(day, n, position):
    return context(day, n, position), minimum.context(day, n, position), slate.context(day, n, position)


def apply(n, position, data, forecasts, scale=1., shift=0., deep=True):
    inputs, price, graph = data
    values, recall = forecasts
    first = minimum.apply(n, position, price, scale, shift)
    neural = shortlist(n, position, inputs, values, scale, shift)
    peers = slate.apply(n, position, graph, scale, shift, deep)
    result = merge(n, position, first, neural, peers)
    return rank(recall, n), first, neural, peers, result

import numpy as np
import pandas as pd

from final_rank.foundation.common import standard
from prepare import cache
from ranking import test_days


def context(day, n, position, speed=1.):
    days = [day] if day < 5 else test_days
    rows = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet',
                                     columns=['price', 'age', 'category', 'prob_mean']) for d in days],
                     ignore_index=True)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    raw = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = raw[np.lexsort((-raw, group))[start[group] + position - 1]]

    def norm(x):
        return standard(x, n).clip(-4, 4)

    scout = np.load(cache / f'eighth/learner/scout_3_{day}.npy')
    net = norm(norm(scout[:, 3]) + norm(scout[:, 4]) + norm(scout[:, 6]))
    age = rows.age.to_numpy('f')
    price = np.log1p(rows.price).to_numpy('f')
    hot = rows.prob_mean.to_numpy()[start] > .15
    parts = rows.category.to_numpy()[start] == 10
    signal = np.zeros(len(price), 'f')
    for size in np.unique(n[n > 20]):
        ids = np.flatnonzero((n == size) & ~parts)
        keep = ~np.eye(size, dtype=bool)[None]
        for offset in range(0, len(ids), 80):
            subset = ids[offset:offset + 80]
            ix = start[subset, None] + np.arange(size)
            time = np.abs(age[ix][:, :, None] - age[ix][:, None, :])
            cost = np.abs(price[ix][:, :, None] - price[ix][:, None, :])
            daily = np.exp(-30 * abs(time - np.round(time)) * speed - .3 * cost)
            recent = 1 / (1 + time * 96 * speed)
            weight = np.where(hot[subset, None, None], daily, recent) * keep
            signal[ix] = (weight * net[ix][:, None]).sum(-1) / (.5 + weight.sum(-1))
    return base, norm(signal), net, hot, parts


def select(n, position, eligible, protected, signals, scale=1., shift=0., hot_enabled=True, cold_enabled=True):
    base, signal, net, hot, parts = signals
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    idx = np.arange(len(position))
    score = base + np.where(hot, .35, .25)[group] * scale * signal
    guard = base + .5 * net
    inside = (position >= 6) & (position <= 10) & ~protected
    best = np.maximum.reduceat(np.where(eligible, score, -np.inf), start)
    worst = np.minimum.reduceat(np.where(inside, guard, np.inf), start)
    use = ~parts & np.where(hot, hot_enabled, cold_enabled) & (best - worst > .1 + shift)
    take = np.minimum.reduceat(np.where(eligible & (score == best[group]), idx, len(idx)), start)[use]
    drop = np.minimum.reduceat(np.where(inside & (guard == worst[group]), idx, len(idx)), start)[use]
    current = position.copy()
    current[take], current[drop] = position[drop], position[take]
    return current

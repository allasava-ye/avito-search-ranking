import numpy as np
import pandas as pd

from final_rank.foundation.common import rank, standard
from prepare import cache
from ranking import test_days

folder = cache / 'ninth/pair9'


def select(day, n, position, previous=None, shift=0., scale=1., margin=0., seeds=(0, 1, 2), conservative=False):
    days = [day] if day < 5 else test_days
    columns = 'category prob_mean prob_std pctr user_item_views_7d user_logcat_views_7d'.split()
    rows = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=columns)
                      for d in days], ignore_index=True)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    index = np.lexsort((position, group))
    raw = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = raw[np.lexsort((-raw, group))[start[group] + position - 1]]
    left = np.repeat(np.flatnonzero(position > 20), 5)
    if not len(left):
        return position.copy()
    who = group[left]
    right = index[start[who] + 5 + np.arange(len(left)) % 5]
    first = np.r_[0, np.flatnonzero(np.diff(who)) + 1]
    invites = who[first]

    def norm(v):
        return standard(v, n).clip(-4, 4)

    def unit(v):
        return v / max(v.std(), 1.e-7)

    def diff(v):
        return unit(v[left] - v[right])

    def bilinear(seed):
        x = np.load(folder / f'pair_{seed}_{day}.npy', mmap_mode='r')
        q, k = np.split(x[:, 6:].astype('f'), 2, 1)
        return (q[left] * k[right] - k[left] * q[right]).sum(1), x[:, 0].astype('f')

    vectors, points = zip(*(bilinear(seed) for seed in seeds))
    duel = unit(np.mean(vectors, axis=0))
    point = diff(np.mean(points, axis=0))
    scout = np.load(cache / f'eighth/learner/scout_3_{day}.npy')
    proxy = diff(norm(scout[:, 1]))
    weak = diff(norm(scout[:, 3]))
    ctr = diff(norm(rows.pctr))
    z = diff(base)
    seen = np.maximum.reduceat(rows.user_item_views_7d.fillna(0).to_numpy(), start) > 0
    known = np.maximum.reduceat(rows.user_logcat_views_7d.fillna(0).to_numpy(), start) > 0
    parts = rows.category.to_numpy()[start] == 10
    hot = (rows.prob_mean.to_numpy()[start] > .15) & ~parts
    cold = ~hot & ~seen & ~parts & (rows.prob_std.to_numpy()[start] < .03)
    proposals = [
        (hot, duel, proxy, .7, .55, .25),
        (seen & ~parts, duel, weak, .7, 1.1, .5),
        (~hot & ~cold & ~parts, duel, ctr, .7, .8, .25),
        (parts, point, weak, .7, 1.1, -.25),
        (~known & ~parts, duel, ctr, .7, .8, .25),
        (cold, duel, ctr, .4, .8, .5),
    ]
    if conservative:
        proposals = [
            (hot, duel, proxy, .7, .44, 0.),
            ((~known | (~hot & ~cold)) & ~parts, duel, ctr, .85, .8, .5),
        ]
    used = n <= 20
    if previous is not None:
        used |= np.maximum.reduceat(previous != position, start)
    chosen = position.copy()
    for eligible, signal, control, weight, balance, threshold in proposals:
        gain = z + balance * scale * unit(signal - (weight + shift) * control)
        best = np.maximum.reduceat(gain, first)
        target = np.full(len(n), -np.inf)
        target[invites] = best
        selected = np.minimum.reduceat(np.where(gain == target[who], np.arange(len(gain)), len(gain)), first)
        use = eligible & ~used & (target > threshold + margin)
        take = selected[use[invites]]
        i, j = left[take], right[take]
        chosen[i], chosen[j] = position[j], position[i]
        used |= use
    assert np.array_equal(rank(-chosen, n), chosen)
    return chosen

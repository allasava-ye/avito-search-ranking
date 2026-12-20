import numpy as np
import pandas as pd

from final_rank.foundation.common import active, standard
from prepare import cache
from ranking import test_days


def context(day, n, position):
    days = [day] if day < 5 else test_days
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    loc = np.minimum(np.arange(5), n[:, None] - 1)
    top = np.lexsort((position, group))[start[:, None] + loc]
    raw = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = raw[np.lexsort((-raw, group))[start[:, None] + loc]]
    fields = ('user_item_views_7d user_logcat_views_7d user_history_present user_logcat_hours_since_view '
              'user_logcat_median_view_price_7d user_logcat_view_share_7d price item_age_days pctr category')
    frame = pd.concat([active(d, fields) for d in days], ignore_index=True)
    signals = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=['cross', 'txt_tri', 'sem_cos'])
                         for d in days], ignore_index=True)

    def read(name, default=0.):
        return frame[name].fillna(default).to_numpy('f')

    def norm(x):
        return standard(x, n).clip(-3, 3).astype('f')

    def highest(x):
        return np.maximum.reduceat(x, start)

    views = read('user_logcat_views_7d')
    hours = read('user_logcat_hours_since_view', 240.)
    median = read('user_logcat_median_view_price_7d', -1.)
    count = read('user_item_views_7d')
    gap = (np.log1p(read('price')) - np.log1p(median.clip(0))).clip(-4, 4)
    gap[median < 0] = 0.
    ctr = norm(read('pctr'))
    sem = norm(.4 * norm(signals.cross) + .25 * norm(signals.txt_tri) + .35 * norm(signals.sem_cos))
    cheap = norm(-np.log1p(read('price')))
    seen = highest(count) > 0
    known = highest(views) > 0
    past = known & ~seen
    unknown = ~known & (highest(read('user_history_present')) == 0)
    mixed = highest(views) != -highest(-views)
    category = read('category')[start]
    old = past & (highest(-hours) <= -24)
    focused = past & (highest(read('user_logcat_view_share_7d')) >= .4)
    newer = read('item_age_days') < hours / 24
    rules = [
        (past & (category == 27), 0, ctr[top], .3, 0.),
        (mixed, 0, norm(newer)[top], .12, 0.),
        (seen, 1, norm(np.log1p(count))[top], .3, 0.),
        (seen, 1, norm(-abs(gap) - .5 * gap)[top], .3, .2),
        (old, 2, norm(abs(gap) < .2)[top], -.2, 0.),
        (unknown, 2, norm(sem + .6 * cheap - .4 * ctr)[top], .3, .1),
        (focused, 2, sem[top], -.3, .2)
    ]
    return top, base, rules


def apply(n, position, data, mode='all', scale=1., shift=0.):
    top, base, rules = data
    valid = np.arange(5) < n[:, None]
    used = np.zeros_like(valid)
    result = position.copy()
    rows = np.arange(len(n))
    for mask, slot, signal, weight, margin in rules:
        if (mode == 'lead' and slot != 0) or (mode == 'rest' and slot == 0):
            continue
        score = base + scale * weight * signal
        target = np.argmax(np.where(valid & (np.arange(5) >= slot), score, -np.inf), axis=1)
        keep = mask & (n > slot + 1) & (target > slot)
        keep &= (score[rows, target] - score[:, slot] > margin + shift)
        keep &= ~used[:, slot] & ~used[rows, target]
        used[keep, slot] = True
        used[keep, target[keep]] = True
        a, b = top[keep, slot], top[keep, target[keep]]
        result[a], result[b] = position[b], position[a]
    return result


def select(day, n, position, mode='all', scale=1., shift=0.):
    return apply(n, position, context(day, n, position), mode, scale, shift)

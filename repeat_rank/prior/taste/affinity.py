import numpy as np
import pandas as pd

from final_rank.foundation.common import standard
from prepare import cache
from ranking import test_days

folder = cache / 'eleventh/taste'


def signals(day, n, position, seeds=(0, 1, 2)):
    days = [day] if day < 5 else test_days
    columns = ('pctr category prob_mean price age cross sem_cos txt_tri price_vs_user_logcat_median_7d '
               'user_item_views_7d user_logcat_views_7d txt_num_conflict txt_cover txt_tlen g_density '
               'path_seen path_missing exp_item_count g_dominated g_round').split()
    raw = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=columns)
                     for d in days], ignore_index=True)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    slots = start[:, None] + np.minimum(np.arange(5), n[:, None] - 1)
    top = np.lexsort((position, group))[slots]
    prior = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = prior[np.lexsort((-prior, group))[slots]]

    def norm(x):
        return standard(x, n).clip(-4, 4)

    def z(x):
        return norm(x).astype('f')

    def transform(name):
        return z(np.arcsinh(raw[name]))

    category = raw.category.to_numpy()[start]
    hot = (raw.prob_mean.to_numpy()[start] > .15) & (category != 10)
    seen = np.maximum.reduceat(raw.user_item_views_7d.fillna(0).to_numpy(), start) > 0
    known = np.maximum.reduceat(raw.user_logcat_views_7d.fillna(0).to_numpy(), start) > 0
    cheap = -norm(np.log1p(raw.price))
    fresh = -norm(np.log1p(raw.age))
    text = norm(norm(raw.cross) + norm(raw.sem_cos) + norm(raw.txt_tri))
    ctr = norm(raw.pctr)
    history = z(transform('user_item_views_7d') + .2 * transform('user_logcat_views_7d'))
    budget = z(-abs(raw.price_vs_user_logcat_median_7d.fillna(0).to_numpy()))
    extra = 'txt_num_conflict txt_cover txt_tlen g_density path_seen path_missing exp_item_count g_dominated g_round'
    x = np.column_stack([cheap, fresh, text, history, budget, z(abs(cheap)), z(cheap * text),
                         z(fresh * cheap), *(transform(k) for k in extra.split())]).astype('f')
    predicted = np.zeros((len(raw), 2), 'f')
    for size in np.unique(n[hot]):
        ids = np.flatnonzero((n == size) & hot)
        for t in range(0, len(ids), 96):
            ix = start[ids[t:t + 96], None] + np.arange(size)
            v = x[ix]
            gram = v @ v.transpose(0, 2, 1)
            diagonal = gram.diagonal(axis1=1, axis2=2)
            distance = np.maximum(0, (diagonal[:, :, None] + diagonal[:, None, :] - 2 * gram) / 20)
            weights = np.exp(-distance) * ~np.eye(size, dtype=bool)
            predicted[ix, 0] = (weights * history[ix][:, None]).sum(-1) / (weights.sum(-1) + .75)
            a = v[:, :, :5]
            at = a.transpose(0, 2, 1)
            kernel = a @ np.linalg.solve(at @ a + np.eye(5) * (size * .7), at)
            influence = kernel.diagonal(axis1=1, axis2=2)
            fitted = (kernel * ctr[ix][:, None]).sum(-1)
            predicted[ix, 1] = (fitted - influence * ctr[ix]) / (1 - influence).clip(.01)
    total = np.zeros((len(raw), 3), 'f')
    for k in seeds:
        path = folder / f'choice_{k}_{day}.npy'
        total += np.load(path, mmap_mode='r')[:, [1, 3, 5]]
    short, single, rank = (norm(col) for col in (total / len(seeds)).T)
    return top, base, hot, known, seen, category, cheap[top], norm(single - .65 * rank)[top], (
        norm(predicted[:, 0])[top], norm(short - .65 * rank)[top], norm(predicted[:, 1])[top]
    )


def apply(n, position, data, previous, mode='near', scale=1., shift=0.):
    top, base, hot, known, seen, category, cheap, single, rest = data
    valid = np.arange(5) < n[:, None]
    used = (previous != position)[top]
    result = previous.copy()
    rows = np.arange(len(n))
    rules = [
        (hot & ~seen & (category != 27), 0, single, .4, 0.),
        (hot & known, 1, rest[0], .3, 0.),
        (hot, 2, rest[1], .3, .1),
        (hot, 3, rest[2], .3, .1)
    ]
    for mask, slot, signal, weight, margin in rules:
        w = weight * scale
        value = (1 - w) * base + w * signal
        target = np.where(valid & (np.arange(5) >= slot), value, -np.inf).argmax(1)
        keep = mask & (n > slot + 1) & (target > slot)
        keep &= (value[rows, target] - value[:, slot] > margin + shift)
        keep &= ~used[:, slot] & ~used[rows, target]
        if slot == 0:
            lower = cheap[rows, target] > cheap[:, 0]
            options = {'near': target == 1, 'price': lower, 'either': lower | (target == 1),
                       'both': lower & (target == 1), 'skip': False}
            keep &= options[mode]
        used[keep, slot] = True
        used[keep, target[keep]] = True
        i = top[keep, slot]
        j = top[keep, target[keep]]
        result[i], result[j] = position[j], position[i]
    return result

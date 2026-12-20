import numpy as np
import pandas as pd

from final_rank.foundation.common import standard
from nominate.groups import unit
from prepare import cache
from ranking import test_days


def context(day, n, position, width=1.):
    days = [day] if day < 5 else test_days
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    columns = ('category price age pctr prob_mean user_item_views_7d user_logcat_views_7d '
               'txt_qnum cross sem_cos txt_tri').split()
    data = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=columns)
                      for d in days], ignore_index=True)

    def read(key):
        return data[key].fillna(0).to_numpy('f')

    def norm(x):
        return standard(x, n).clip(-4, 4).astype('f')

    raw = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = raw[np.lexsort((-raw, group))[start[group] + position - 1]]
    price = np.log1p(read('price'))
    age = np.log1p(read('age'))
    ctr = norm(read('pctr'))
    sem = norm(norm(read('cross')) + norm(read('sem_cos')) + norm(read('txt_tri')))
    seen = norm(np.log1p(read('user_item_views_7d')))
    scout = np.load(cache / f'eighth/learner/scout_3_{day}.npy')
    view = norm(np.load(cache / f'sixth/nets/view_3_{day}.npy')[:, 0])
    score = norm(norm(scout[:, 0]) + norm(scout[:, 6]) + view)
    residual = norm(score - .75 * norm(scout[:, 1]))
    hidden = norm(ctr - .65 * score - .35 * sem)
    cash = norm(price)
    signals = np.zeros((9, len(base)), 'f')
    values = np.column_stack([base, ctr, score, seen, residual, cash]).astype('f')
    with np.load(cache / 'step6/basis.npz') as basis:
        transform = basis['axes'][:, :72] * basis['scales'][:72]
        center = basis['mean']
    offset = 0
    for d in days:
        with np.load(cache / f'step6/text_{d}.npz') as text:
            title = unit((text['t'].astype('f') - center) @ transform)
            query = unit((text['q'].astype('f') - center) @ transform)
            index = text['ix']
        count = n[offset:offset + len(query)]
        for size in np.unique(count[count > 5]):
            rows = np.flatnonzero(count == size) + offset
            pair = ~np.eye(size, dtype=bool)[None]
            for j in range(0, len(rows), 80):
                h = rows[j:j + 80]
                ix = start[h, None] + np.arange(size)
                f = title[index[ix - start[offset]]]
                q = query[h - offset, None]
                orth = unit(f - (f * q).sum(-1, keepdims=True) * q)
                sim = (1 - orth @ orth.transpose(0, 2, 1)).clip(0, 2)
                gap = np.abs(price[ix][:, :, None] - price[ix][:, None, :])
                time = np.abs(age[ix][:, :, None] - age[ix][:, None, :])

                def graph(distance):
                    k = np.exp(-width * distance) * pair
                    mass = k.sum(-1)
                    demand = (k / (.35 + mass[:, :, None])) @ values[ix]
                    return k, mass, demand

                _, mass, demand = graph(3.3 * sim + .55 * gap)
                signals[0, ix] = demand[:, :, 0]
                signals[1, ix] = demand[:, :, 1]
                signals[2, ix] = demand[:, :, 2]
                signals[3, ix] = demand[:, :, 3]
                signals[4, ix] = demand[:, :, 5] - cash[ix] * mass / (.35 + mass)
                k, _, demand = graph(.75 * sim + 3.4 * gap)
                signals[5, ix] = demand[:, :, 1]
                tail = k * (position[ix] > 10)[:, None]
                signals[6, ix] = (tail * hidden[ix][:, None]).sum(-1) / (.4 + tail.sum(-1))
                _, _, demand = graph(sim + .9 * gap + 1.6 * time)
                signals[7, ix] = demand[:, :, 0]
                signals[8, ix] = demand[:, :, 4]
        offset += len(count)
    assert offset == len(n)
    part = read('category')[start] == 10
    hot = (read('prob_mean')[start] > .15) & ~part
    cold = ~part & ~hot
    unknown = np.maximum.reduceat(read('user_logcat_views_7d'), start) == 0
    fashion = read('category')[start] == 27
    num = read('txt_qnum')[start] > 0
    table = [norm(x).astype('f2') for x in signals]
    return base, table, (part, hot, cold, unknown, fashion, num)


def apply(n, position, data, policy='mixed', scale=1., shift=0., gate=1.7, required=.5):
    base, table, (part, hot, cold, unknown, fashion, num) = data
    start = n.cumsum() - n
    loc = np.arange(len(n))
    order = np.lexsort((position, np.repeat(loc, n)))
    listed = order[start[:, None] + np.minimum(np.arange(20), n[:, None] - 1)]
    far = [
        (part, 7, .35, .1, 2, 1),
        (unknown, 1, .35, .2, 2, -1),
        (hot, 3, .35, .1, 4, 0),
        (num, 8, .35, .1, 4, 1),
    ]
    near = [
        (unknown, 5, .35, .2, 2, 0),
        (fashion, 2, .35, .1, 2, 0),
        (hot, 0, .35, .1, 2, 0),
        (cold, 4, .35, .2, 2, 1),
        (cold, 6, .25, .2, 2, 1),
    ]
    if policy == 'small':
        near = near[:2] + [(hot, 2, .35, .1, 2, 0)]
        required = 1.5
    if policy == 'compact':
        near = near[:2] + [(hot, 2, .35, .1, 2, 0)]
    stages = [(11, far), (6, near)]
    if policy in ('compact', 'small'):
        stages.reverse()
    if policy == 'near':
        stages = stages[1:]
    if policy == 'far':
        stages = stages[:1]
    result = position.copy()
    used = np.zeros(len(n), bool)
    for begin, rules in stages:
        outside = listed[:, begin - 1:10 if begin == 6 else 20]
        for eligible, key, w, cut, first, guard in rules:
            inside = listed[:, first - 1:5]
            v = table[key]
            high = base[outside] + w * scale * v[outside].astype('f')
            low = base[inside] + w * scale * v[inside].astype('f')
            i = outside[loc, high.argmax(1)]
            j = inside[loc, low.argmin(1)]
            use = eligible & ~used & (n >= begin) & (high.max(1) - low.min(1) > cut + shift)
            if guard == 1:
                use &= v[i] > gate
            if guard == -1:
                use &= v[j] < -gate
            if begin == 6:
                use &= (v[i] > required) & (v[j] < 0.)
            result[i[use]], result[j[use]] = position[j[use]], position[i[use]]
            used |= use
    return result


def select(day, n, position, policy='mixed'):
    return apply(n, position, context(day, n, position), policy)

import numpy as np
import pandas as pd

from final_rank.foundation.common import standard
from nominate.groups import unit
from prepare import cache
from ranking import test_days


def context(day, n, position, width=1.):
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    raw = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = raw[np.lexsort((-raw, group))[start[group] + position - 1]]
    days = [day] if day < 5 else test_days
    columns = 'price age category prob_mean user_logcat_views_7d'.split()
    data = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=columns)
                      for d in days], ignore_index=True)

    def norm(x):
        return standard(x, n).clip(-4, 4).astype('f')

    price = np.log1p(data.price.fillna(0).to_numpy('f'))
    age = np.log1p(data.age.fillna(0).to_numpy('f'))
    view = norm(np.load(cache / f'sixth/nets/view_3_{day}.npy')[:, 0])
    scout = norm(np.load(cache / f'eighth/learner/scout_3_{day}.npy')[:, 6])
    values = np.column_stack([scout, view, norm(age)])
    signals = np.zeros((9, len(price)), dtype='f')
    with np.load(cache / 'step6/basis.npz') as basis:
        transform = basis['axes'][:, :64] * basis['scales'][:64]
        mean = basis['mean']
    offset = 0
    for d in days:
        with np.load(cache / f'step6/text_{d}.npz') as text:
            title = unit((text['t'].astype('f') - mean) @ transform)
            query = unit((text['q'].astype('f') - mean) @ transform)
            index = text['ix']
        count = n[offset:offset + len(query)]
        for size in np.unique(count[count > 20]):
            rows = np.flatnonzero(count == size) + offset
            for j in range(0, len(rows), 80):
                h = rows[j:j + 80]
                ix = start[h, None] + np.arange(size)
                x = title[index[ix - start[offset]]]
                q = query[h - offset, None]
                orth = unit(x - (x * q).sum(-1, keepdims=True) * q)
                sim = (1 - orth @ orth.transpose(0, 2, 1)).clip(0, 2)
                cost = np.abs(price[ix][:, :, None] - price[ix][:, None, :])
                gap = np.abs(age[ix][:, :, None] - age[ix][:, None, :])

                def gather(distance):
                    k = np.exp(-width * distance) * (~np.eye(size, dtype=bool))
                    density = k.sum(-1)
                    top = k * (position[ix] <= 10)[:, None]
                    avg = (k / (.25 + density[:, :, None])) @ values[ix]
                    return k, top, avg

                k, top, avg = gather(3.3 * sim + .45 * cost)
                signals[0, ix] = 2 * np.log1p(top.sum(-1)) - np.log1p(k.sum(-1))
                signals[1, ix] = avg[:, :, 0]
                signals[4, ix] = avg[:, :, 1]
                k, top, avg = gather(.7 * sim + 4 * cost)
                signals[2, ix] = avg[:, :, 2]
                signals[3, ix] = top.max(-1)
                signals[7, ix] = avg[:, :, 0]
                signals[8, ix] = -(k * (position[ix] > 20)[:, None]).sum(-1)
                _, top, avg = gather(1.3 * gap + .8 * cost + .95 * sim)
                signals[5, ix] = top.max(-1)
                signals[6, ix] = avg[:, :, 0]
        offset += len(query)
        del title, query
    assert offset == len(n)
    parts = data.category.to_numpy()[start] == 10
    cold = (data.prob_mean.to_numpy()[start] <= .15) & ~parts
    known = np.maximum.reduceat(data.user_logcat_views_7d.fillna(0).to_numpy(), start) > 0
    return base, [norm(x) for x in signals], cold, parts, known


def apply(n, position, eligible, protected, data, policy='base', scale=1., shift=0., gate=1.5):
    base, signals, cold, parts, known = data
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    idx = np.arange(len(position))
    order = np.lexsort((position, group))
    slots = start[:, None] + np.minimum(np.arange(5, 10), n[:, None] - 1)
    near = order[slots]
    blocked = protected[near]
    untouched = ~np.maximum.reduceat(protected, start)
    free = ~blocked.all(1) & (n > 20)
    current = position.copy()
    rules = [
        (cold, .2, 0.), (cold, .35, .2), (cold, .2, 0.), (cold, .2, 0.),
        (parts, .5, .2), (~known, .35, .4), (~known, .35, .4), (known, .35, .4),
        (known, .35, .4)
    ]
    for k, (valid, weight, margin) in enumerate(rules):
        if k == 5 and policy in ('simple', 'narrow'):
            continue
        if k == 8 and policy != 'expanded':
            continue
        x = signals[k]
        score = base + weight * scale * x
        high = np.maximum.reduceat(np.where(eligible, score, -np.inf), start)
        winner = eligible & (score == high[group])
        i = np.minimum.reduceat(np.where(winner, idx, len(idx) - 1), start)
        j = near[np.arange(len(n)), np.argmin(np.where(blocked, np.inf, score[near]), axis=1)]
        use = free & valid & (high - score[j] > margin + shift)
        if policy == 'narrow' and k in (0, 4):
            use &= untouched if k == 0 else position[j] == 10
        else:
            use &= x[j] < -gate if k in (2, 3) else x[i] > gate
        current[i[use]], current[j[use]] = position[j[use]], position[i[use]]
        free &= ~use
    return current


def select(day, n, position, eligible, protected, policy='base'):
    data = context(day, n, position)
    return apply(n, position, eligible, protected, data, policy)

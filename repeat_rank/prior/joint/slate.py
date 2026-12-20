import numpy as np
import pandas as pd

from final_rank.foundation.common import standard
from nominate.groups import unit
from prepare import cache
from ranking import test_days


def context(day, n, position):
    days = [day] if day < 5 else test_days
    columns = 'category price age pctr prob_mean txt_qnum user_item_views_7d user_logcat_views_7d cross sem_cos txt_tri'.split()
    raw = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=columns)
                     for d in days], ignore_index=True)
    s = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)

    def read(name):
        return raw[name].fillna(0).to_numpy('f')

    def z(x):
        return standard(x, n).clip(-4, 4).astype('f')

    def grab(path, keys):
        count = 3 if '{}' in path else 1
        data = np.zeros((len(position), len(keys)), dtype='f')
        for k in range(count):
            data += np.load(cache / f'{path.format(k)}_{day}.npy', mmap_mode='r')[:, keys]
        return [z(v / count) for v in data.T]

    v, pr, cl = grab('sixth/nets/view_3', [0, 2, 3])
    rec, book = grab('seventh/retriever/recall_6', [0, 3])
    u, pu, c = grab('eighth/learner/scout_3', [0, 1, 2])
    w, pw, direct = grab('ninth/pair9/pair_{}', [0, 3, 2])
    t, pt, ct, one, see = grab('eleventh/taste/choice_{}', [0, 5, 2, 3, 6])
    ctr = z(read('pctr'))
    sem = z(z(read('cross')) + z(read('sem_cos')) + z(read('txt_tri')))
    score = z(v + u + w + t + rec)
    rank = z(pu + pw + pr + pt)
    visit = z(ctr + cl + book + see)
    single = z(c + direct + one)
    vote = np.column_stack([v, rec, u, w, t, single, ct, visit, sem, ctr])
    ratio = z(score - rank)
    delta = z(ctr - .5 * rank - .5 * score)
    prior = z(np.load(cache / f'step5/new_{day}.npy'))
    base = prior[np.lexsort((-prior, group))[s[group] + position - 1]]
    price = np.log1p(read('price'))
    age = np.log1p(read('age'))
    signal = np.zeros((11, len(position)), 'f')
    signal[9] = sem - score
    fresh = z(-age)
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
        for size in np.unique(count[count > 2]):
            rows = np.flatnonzero(count == size) + offset
            pair = ~np.eye(size, dtype=bool)[None]
            for j in range(0, len(rows), 80):
                h = rows[j:j + 80]
                ix = s[h, None] + np.arange(size)
                f = title[index[ix - s[offset]]]
                q = query[h - offset, None]
                ort = unit(f - (f * q).sum(-1, keepdims=True) * q)
                sim = (1 - ort @ ort.transpose(0, 2, 1)).clip(0, 2)
                gap = abs(price[ix][:, :, None] - price[ix][:, None, :])
                prob = abs(ctr[ix][:, :, None] - ctr[ix][:, None, :])
                votes = vote[ix]
                voters = np.mean((votes[:, :, None, :] - votes[:, None, :, :]) ** 2, axis=3)

                def graph(distance):
                    k = np.exp(-distance) * pair
                    return k, k / (.5 + k.sum(-1, keepdims=True))

                def avg(k, v):
                    return (k * v[ix][:, None, :]).sum(-1)

                k, weights = graph(1.15 * voters + .5 * sim + .3 * gap)
                occupied = (k * (position[ix] <= 5)[:, None, :]).sum(-1)
                signal[8, ix] = np.log1p(k.sum(-1)) - np.log1p(occupied)
                signal[10, ix] = avg(weights, fresh)
                signal[0, ix] = avg(weights, sem)
                signal[2, ix] = (k * (position[ix] <= 5)[:, None, :]).max(-1)
                k, weights = graph(1.8 * sim + .65 * gap + .75 * prob)
                signal[1, ix] = avg(weights, ratio)
                signal[4, ix] = np.log1p(k.sum(-1))
                time = abs(age[ix][:, :, None] - age[ix][:, None, :])
                k, weights = graph(3.6 * sim + 1.6 * gap + .1 * time)
                tail = k * (position[ix] > 10)[:, None, :]
                signal[3, ix] = avg(tail, delta) / (.5 + tail.sum(-1))
                signal[5, ix] = avg(weights, sem)
                signal[6, ix] = (k * (position[ix] == 1)[:, None, :]).sum(-1)
                signal[7, ix] = avg(weights, score)
        offset += len(count)
        del title, query
    assert offset == len(n)
    signals = [z(x) for x in signal]
    signals[7] = score - .8 * signals[7]
    cat = read('category')[s]
    cold = (read('prob_mean')[s] <= .15) & (cat != 10)
    visits = read('user_item_views_7d') + read('user_logcat_views_7d')
    empty = np.maximum.reduceat(visits, s) == 0
    return base, signals, (empty, n < 35, cat == 27, cold, read('txt_qnum')[s] == 0)


def apply(n, position, data, scale=1., shift=0., deep=True):
    base, signals, (empty, short, wear, cold, generic) = data
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    index = np.lexsort((position, group))
    slots = start[:, None] + np.minimum(np.arange(5), n[:, None] - 1)
    valid = np.arange(5) < n[:, None]
    result = position.copy()
    rules = [(short, 10, .4, .15), (short, 1, -.4, 0.), (wear, 2, .4, 0.),
             (cold, 5, .2, .15), (wear, 1, -.4, 0.), (generic, 5, .2, .15),
             (generic, 2, .2, .15), (generic, 5, -.2, 0.)]
    if deep:
        rules = [(empty, 20, .4, 0.), (wear, 20, .4, .15), (cold, 20, .4, 0.)] + rules
        signals = signals[8:] + signals[:8]
    p = position[index] - 1
    for signal, (mask, begin, weight, cut) in zip(signals, rules):
        score = (base + weight * scale * signal)[index]
        front = score[slots]
        if begin >= 5:
            front[~valid] = np.inf
            low = start + np.minimum(front[:, 1:].argmin(1) + 1, n - 1)
            candidates = np.where((p >= begin) & ((p < 10) | (begin >= 10)), score, -np.inf)
            maximum = np.maximum.reduceat(candidates, start)
            high = np.minimum.reduceat(np.where(candidates == maximum[group], start[group] + p, len(p)), start)
        else:
            c = np.where(valid[:, begin + 1:], front[:, begin + 1:], -np.inf)
            high = start + np.minimum(c.argmax(1) + begin + 1, n - 1)
            low = start + np.minimum(begin, n - 1)
            maximum = c.max(1)
        swap = mask & (maximum - score[low] > cut + shift)
        a, b = index[low[swap]], index[high[swap]]
        free = (position[a] == result[a]) & (position[b] == result[b])
        result[a[free]], result[b[free]] = position[b[free]], position[a[free]]
    return result

import numpy as np
import pandas as pd

from final_rank.foundation.common import rank, standard
from pick.selection import exchange
from prepare import cache
from ranking import test_days


def neighbors(day, n, position, temperature=1):
    days = [day] if day < 5 else test_days
    columns = ('category pctr price age user_logcat_views_7d txt_tlen txt_twords txt_tnum '
               'txt_caps txt_latin txt_punct prob_mean txt_tri cross sem_cos path_missing').split()
    frame = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=columns)
                       for d in days], ignore_index=True)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    raw = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = raw[np.lexsort((-raw, group))[start[group] + position - 1]]

    def col(key):
        return frame[key].fillna(0).to_numpy('f')

    def norm(x):
        return standard(x, n).clip(-4, 4)

    ctr = norm(col('pctr'))
    net = norm(np.load(cache / f'sixth/nets/view_3_{day}.npy')[:, 0])
    text = norm(.4 * norm(col('cross')) + .3 * norm(col('sem_cos')) + .3 * norm(col('txt_tri')))
    signal = np.column_stack([ctr, base, net, norm(col('path_missing')), text]).astype('f')
    cash = col('price')
    price = np.log1p(cash)
    rounded = (cash % 100 == 0).astype('f') + .7 * (cash % 1000 == 0) + .7 * (cash % 10 == 0)
    age = col('age')
    hours = np.log1p(age)
    length, words, digits, caps, latin, punct = map(col, 'txt_tlen txt_twords txt_tnum txt_caps txt_latin txt_punct'.split())
    out = np.zeros_like(signal)
    for m in np.unique(n[n > 20]):
        rows = np.flatnonzero(n == m)
        keep = ~np.eye(m, dtype=bool)[None]
        for offset in range(0, len(rows), 80):
            i = start[rows[offset:offset + 80], None] + np.arange(m)

            def diff(a):
                return np.abs(a[i][:, :, None] - a[i][:, None, :])

            def aggregate(dist, a, b):
                weights = np.exp(-dist * temperature) * keep
                weights /= weights.sum(axis=-1, keepdims=True) + .5
                out[i, a:b] = weights @ signal[i, a:b]

            shape = (.07 * diff(length) + .25 * diff(words) + .4 * diff(caps).clip(0, 2)
                     + .55 * diff(punct) + .5 * diff(digits) + .8 * diff(latin).clip(0, 1.5))
            gap = diff(age)
            style = diff(rounded)
            cost = diff(price)
            aggregate(diff(cash % 100).clip(0, 1) + .9 * style + cost, 0, 2)
            aggregate(.6 * shape + .6 * style + 1.25 * cost, 2, 3)
            aggregate(shape, 3, 4)
            aggregate(np.log1p(40 * np.abs(gap - np.round(gap))) + .3 * diff(hours), 4, 5)
    parts = col('category')[start] == 10
    popular = (col('prob_mean')[start] > .15) & ~parts
    clothing = col('category')[start] == 27
    history = np.maximum.reduceat(col('user_logcat_views_7d'), start) > 0
    return base, [norm(a) for a in out.T], (popular, parts, clothing, history)


def rerank(n, position, context, extended=False):
    base, (cash, demand, joint, missing, time), (hot, parts, cloth, history) = context
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    index = np.arange(len(position))
    outside = position > 20
    inside = start[:, None] + np.minimum(np.arange(5, 10), n[:, None] - 1)
    near = np.lexsort((position, group))[inside]
    take = np.zeros(len(n), int)
    drop = np.zeros(len(n), int)
    available = n > 20

    def rule(mask, x, alpha, threshold=0, top=100, bottom=0, gap=0):
        score = base + alpha * x
        high = np.maximum.reduceat(np.where(outside, score, -np.inf), start)
        chosen = outside & (score == high[group])
        i = np.minimum.reduceat(np.where(chosen, index, len(index) - 1), start)
        j = near[np.arange(len(n)), np.argmin(score[near], axis=1)]
        order = rank(x, n)
        ok = mask & available & (high - score[j] > threshold)
        ok &= (order[i] <= top) & (order[j] > bottom) & (x[i] - x[j] > gap)
        take[ok], drop[ok] = i[ok], j[ok]
        available[ok] = False

    rule(hot, cash, .2, gap=3)
    rule(parts, joint, .4, top=3)
    rule(cloth, -missing, .3)
    rule(n > 20, time, .2, .15, 5, 20)
    rule(history, demand, .25, .3, bottom=25)
    if extended:
        rule(~history, demand, .4, .3, 3, 25)
    return exchange(position, take, drop, (n > 20) & ~available)


def select(day, n, position, extended=False):
    return rerank(n, position, neighbors(day, n, position), extended)

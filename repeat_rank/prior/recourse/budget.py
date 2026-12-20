import numpy as np
import pandas as pd

from final_rank.foundation.common import standard
from pick.selection import exchange
from prepare import cache
from ranking import test_days


def support(day, n, position, width=1.):
    days = [day] if day < 5 else test_days
    columns = 'category price age pctr prob_mean price_vs_user_logcat_median_7d user_logcat_hours_since_view user_logcat_views_7d'
    data = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=columns.split())
                      for d in days], ignore_index=True)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    base = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = base[np.lexsort((-base, group))[start[group] + position - 1]]

    def norm(x):
        return standard(x, n).clip(-4, 4)

    price = np.log1p(data.price.fillna(0).to_numpy('f'))
    age = np.log1p(data.age.fillna(0).to_numpy('f'))
    gap = abs(data.price_vs_user_logcat_median_7d.fillna(5).to_numpy('f'))
    hours = data.user_logcat_hours_since_view.fillna(200).to_numpy('f')
    view = np.load(cache / f'sixth/nets/view_3_{day}.npy')
    residual = norm(norm(data.pctr) - norm(view[:, 2]))
    values = np.column_stack([norm(view[:, 0]), residual, np.exp(.6 * base)]).astype('f')
    profiles = np.zeros((4, len(price)), dtype='f')
    for count in np.unique(n[n > 20]):
        rows = np.flatnonzero(n == count)
        other = ~np.eye(count, dtype=bool)
        for t in range(0, len(rows), 128):
            ix = start[rows[t:t + 128], None] + np.arange(count)

            def difference(x):
                return np.abs(x[ix][:, :, None] - x[ix][:, None, :])

            def neighbors(distance, source):
                weights = np.exp(-width * distance) * other
                return weights / (.5 + weights.sum(-1, keepdims=True)) @ values[ix][:, :, source]

            cost = difference(price)
            stock = difference(age)
            budget = 1.4 * difference(gap) + .8 * cost + .3 * stock + np.minimum(difference(hours), 2)
            profiles[0, ix] = neighbors(2.45 * cost, slice(0, 1))[:, :, 0]
            profiles[1, ix] = neighbors(1.8 * stock, slice(1, 2))[:, :, 0]
            cluster = neighbors(budget, slice(1, 3))
            profiles[2, ix], profiles[3, ix] = cluster[:, :, 0], cluster[:, :, 1]

    known = np.maximum.reduceat(data.user_logcat_views_7d.fillna(0).to_numpy(), start) > 0
    high = data.prob_mean.to_numpy()[start] > .15
    parts = data.category.to_numpy()[start] == 10
    segment = np.select([parts, ~known, ~high], [2, 0, 1], default=3)
    signal = profiles[segment[group], np.arange(len(group))]
    return base, norm(signal), segment


def select(day, n, position, scale=1., margin=0., width=1.):
    base, signal, segment = support(day, n, position, width)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    weight = np.array([.4, -.2, -.25, .2])[segment]
    threshold = np.array([.3, .3, .1, 0.])[segment]
    score = base + scale * weight[group] * signal
    take = np.lexsort((-score, position <= 20, group))[start]
    inside = (position >= 6) & (position <= 10)
    drop = np.lexsort((position, score, ~inside, group))[start]
    use = (n > 20) & (score[take] - score[drop] > threshold + margin)
    return exchange(position, take, drop, use)

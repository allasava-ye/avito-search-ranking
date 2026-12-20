import numpy as np
import pandas as pd
from scipy.special import expit

from final_rank.foundation.common import rank, standard
from prepare import cache
from ranking import test_days
from recover14 import coverage

rules = [
    (0, 10, .2, 3, 0, .35, 1),
    (0, 10, .4, 6, 4, .35, 12),
    (1, 8, .4, 4, 1, .35, 13),
    (0, 16, .4, 0, 0, .35, 7),
    (1, 12, .2, 5, 1, .35, 10),
    (1, 10, .2, 5, 3, .35, 9),
    (0, 10, .2, 3, 1, .35, 2),
    (1, 2, .4, 1, 2, .35, 0)
]


class Pool:
    def __init__(self, day, n, panel, net):
        days = [day] if day < 5 else test_days
        names = 'price age prob_mean pctr txt_qnum txt_tri cross sem_cos category user_item_views_7d user_logcat_views_7d'
        raw = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=names.split())
                         for d in days], ignore_index=True).fillna(0.)
        self.day = day
        self.n = n
        self.s = s = n.cumsum() - n
        self.g = g = np.repeat(np.arange(len(n)), n)
        self.p = p = panel[:, -1].astype('i8')
        self.used = panel.min(1) <= 10
        self.order = np.lexsort((p, g))
        prior = standard(np.load(cache / f'step5/new_{day}.npy'), n)
        self.b = prior[np.lexsort((-prior, g))[s[g] + p - 1]]
        old = rank(prior, n)
        self.risk, extra, one, far = expit(net[s, 7:]).T
        hot = raw.prob_mean.to_numpy()[s] > .15
        category = raw.category.to_numpy()[s]
        history = np.maximum.reduceat(raw.user_item_views_7d.to_numpy() + raw.user_logcat_views_7d.to_numpy(), s) > 0
        numbers = raw.txt_qnum.to_numpy()[s] > 0

        def z(v):
            return standard(v, n).clip(-4, 4).astype('f')

        price = z(-np.log1p(raw.price))
        fresh = z(-np.log1p(raw.age))
        rated = z(raw.pctr)
        text = z(z(raw.txt_tri) + z(raw.cross) + z(raw.sem_cos))
        common, head, tail, single, deep, buy, more = map(z, net[:, :7].T)
        self.masks = np.array([n > 10, self.risk > .375, self.risk > .425, one > .5, far > .14, extra > .6,
                               hot, ~hot, history, ~history, n < 35, n >= 35, category == 27, category == 10,
                               numbers, ~numbers])
        self.signals = [tail, single, deep, more, buy, z(tail - .6 * common), z(head - .65 * tail),
                        z(single - .7 * common), z(tail + single - .6 * rated), z(price + fresh - .5 * common),
                        text, rated, price, fresh, z(tail - .6 * text), z(deep - .5 * head), z(more + .5 * text - .4 * common)]
        self.judge = [head, common, z(head - .65 * common), z(price + fresh), z(head - .6 * tail),
                      z(fresh + price + head), z(head + text), z(rated - .55 * common)]
        back = (p >= 6) & (p <= 10)
        self.sources = [~self.used, (p > 10) & (old > 10), (p > 20) & (old > 10)]
        self.targets = [back & np.all(panel == p[:, None], 1), p == 10, back & (p == old),
                        back & (panel.max(1) <= 10), back & (p >= 8) & (p == old)]
        self.context = coverage.context(day, n, p)
        self.anchor = coverage.select(n, p, self.context)
        self.free = ~np.maximum.reduceat(self.anchor != p, s)

    def best(self, score, eligible):
        value = np.where(eligible, score, -np.inf)
        maximum = np.maximum.reduceat(value, self.s)
        winner = np.minimum.reduceat(np.where(value == maximum[self.g], np.arange(len(value)), len(value)), self.s)
        return winner, maximum

    def choose(self, proposals=rules, scale=1., shift=0.):
        result = self.anchor.copy() if scale == 1. and shift == 0. else coverage.select(
            self.n, self.p, self.context, .11 * scale, .225 + shift)
        free = ~np.maximum.reduceat(result != self.p, self.s)
        stages = [result.copy()]
        for group, i, w, k, j, cut, g in proposals:
            a, high = self.best(self.b + w * scale * self.signals[i], self.sources[group])
            b, low = self.best(-self.b - w * scale * self.judge[k], self.targets[j])
            use = free & self.masks[g] & (high + low > cut + shift)
            result[a[use]], result[b[use]] = self.p[b[use]], self.p[a[use]]
            free &= ~use
            stages.append(result.copy())
        return stages

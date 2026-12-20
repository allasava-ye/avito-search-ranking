import numpy as np
import pandas as pd

from final_rank.foundation.common import rank, standard
from finish.selection import forecast
from metric import sizes
from pick import prices, typical
from prepare import cache
from ranking import test_days

folder = cache / 'sixth'


def exchange(position, left, right, use):
    out = position.copy()
    i, j = left[use], right[use]
    out[i], out[j] = position[j], position[i]
    return out


class Ranking:
    def __init__(self, day, n):
        days = [day] if day < 5 else test_days
        columns = ['category', 'prob_mean', 'prob_std', 'pctr', 'user_item_views_7d']
        rows = pd.concat(
            [pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=columns) for d in days],
            ignore_index=True,
        )
        self.n = n
        self.start = n.cumsum() - n
        self.group = np.repeat(np.arange(len(n)), n)
        self.top = self.start[:, None] + np.minimum(np.arange(10), n[:, None] - 1)
        self.row = np.arange(len(n))
        context = rows.iloc[self.start]
        seen = np.maximum.reduceat(rows.user_item_views_7d.fillna(0).to_numpy(), self.start) > 0
        low = (context.category != 10) & (context.prob_mean <= 0.15) & (context.prob_std < 0.03)
        self.cold = low.to_numpy() & ~seen
        self.base = standard(np.load(cache / f'step5/new_{day}.npy'), n)
        self.initial = rank(self.base, n)
        self.sorted = self.base[np.lexsort((-self.base, self.group))]
        self.ctr = standard(rows.pctr, n).clip(-4, 4)
        scores = np.load(folder / f'nets/view_3_{day}.npy')[:, 0]
        self.net = standard(scores, n).clip(-4, 4)
        self.changes = np.concatenate([np.load(prices.folder / f'{d}.npy') for d in days])
        assert n.sum() == len(self.net) == len(self.changes) == len(rows)

    def ten(self, position):
        return np.lexsort((position, self.group))[self.top]

    def values(self, position):
        return self.sorted[self.start[self.group] + position - 1]

    def favorite(self, top, signal, weight):
        score = (1 - weight) * self.base[top] + weight * signal[top]
        return top[self.row, score.argmax(1)]

    def first(self, position, weight=0.35):
        top = self.ten(position)
        front = top[:, 0]
        best = self.favorite(top, self.ctr, weight)
        control = self.favorite(top, self.net, weight)
        use = self.cold & (self.initial[front] == 1) & (control != best) & (best != front)
        return exchange(position, front, best, use)

    def update(self, position, weight=0.5):
        val = self.values(position) + weight * self.changes
        order = np.lexsort((position, -val, self.group))
        result = position.copy()
        result[order] = np.arange(len(order)) - self.start[self.group] + 1
        used = np.maximum.reduceat(np.abs(self.changes), self.start) > 1.e-6
        return np.where(used[self.group], result, position)

    def second(self, position, weight=0.4):
        top = self.ten(position)[:, 1:]
        here = top[:, 0]
        p = self.favorite(top, self.ctr, weight)
        q = self.favorite(top, self.net, weight)
        best = np.where(self.cold, p, q)
        other = np.where(self.cold, q, p)
        use = (other == here) & (best != here) & (self.n >= 3)
        return exchange(position, here, best, use)

    def outside(self, position, weight=0.4):
        value = (1 - weight) * self.values(position) + weight * self.net
        inside = (position >= 6) & (position <= 10)
        high = np.maximum.reduceat(np.where(position > 10, value, -np.inf), self.start)
        low = np.minimum.reduceat(np.where(inside, value, np.inf), self.start)
        ix = np.arange(len(value))
        take = np.minimum.reduceat(np.where((position > 10) & (value == high[self.group]), ix, len(ix) - 1), self.start)
        drop = np.minimum.reduceat(np.where(inside & (value == low[self.group]), ix, len(ix) - 1), self.start)
        use = (high - low > 0.35) & (rank(self.net, self.n)[take] <= 3)
        return exchange(position, take, drop, use)


def order(day, frame, count, cached):
    n = sizes(frame.search_id)
    base = forecast(day, frame, count, cached)[-1]
    model = Ranking(day, n)
    _, adjusted = typical.refine(day, n, base)
    lead = model.first(adjusted)
    moved = model.update(lead)
    second = model.second(moved)
    final = model.outside(second)
    assert np.array_equal(rank(-final, n), final)
    return base, adjusted, lead, moved, second, final

import numpy as np
import pandas as pd

from final_rank.foundation.common import rank, standard
from pick.selection import exchange
from prepare import cache
from ranking import test_days

folder = cache / 'eighth/learner'


def select(day, n, position, shift=0., top=0, bottom=0, count=3):
    days = [day] if day < 5 else test_days
    columns = ['category', 'prob_mean', 'prob_std', 'pctr', 'user_item_views_7d']
    rows = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=columns)
                      for d in days], ignore_index=True)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    index = np.arange(len(position))
    slots = np.arange(len(n))
    inside = start[:, None] + np.minimum(np.arange(5, 10), n[:, None] - 1)
    near = np.lexsort((position, group))[inside]
    far = position > 20

    def norm(x):
        return standard(x, n).clip(-4, 4)

    context = rows.iloc[start]
    seen = np.maximum.reduceat(rows.user_item_views_7d.fillna(0).to_numpy(), start) > 0
    parts = context.category.to_numpy() == 10
    high = context.prob_mean.to_numpy() > .15
    cold = ~high & ~parts & ~seen & (context.prob_std.to_numpy() < .03)
    ctr = norm(rows.pctr) * (.4 + shift)
    six = norm(np.load(cache / f'sixth/nets/view_3_{day}.npy')[:, 0])
    seven = norm(np.load(cache / f'seventh/retriever/recall_6_{day}.npy')[:, 0])
    scores = np.load(folder / f'scout_{count}_{day}.npy')
    plain, proxy, _, tail, duel, drop, single = (norm(v).astype('f') for v in scores.T)
    prior = (.5 + shift) * proxy
    weak = norm(drop + duel + plain)
    missing = norm(tail + duel + single) - prior
    lower = drop - ctr
    rules = [
        (cold, missing, seven, 18, 25),
        (cold, lower, lower, 18, 25),
        (high & ~parts, lower, lower, 3, 15),
        (cold, six - ctr, weak, 10, 24),
        (parts, duel - ctr, weak, 5, 20),
        (parts | seen, tail - prior, -position, 5, 20),
    ]

    used = n <= 20
    chosen = position.copy()
    for eligible, signal, guard, best, worst in rules:
        priority = rank(norm(signal), n)
        best_rank = np.minimum.reduceat(np.where(far, priority, len(position)), start)
        winner = far & (priority == best_rank[group])
        take = np.minimum.reduceat(np.where(winner, index, len(index) - 1), start)
        remove = near[slots, guard[near].argmin(1)]
        ok = eligible & ~used & (best_rank <= best + top) & (priority[remove] > worst + bottom)
        chosen = exchange(chosen, take, remove, ok)
        used |= ok
    assert np.array_equal(rank(-chosen, n), chosen)
    return chosen

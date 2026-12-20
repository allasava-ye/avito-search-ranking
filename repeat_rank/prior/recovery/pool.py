import numpy as np
import pandas as pd

from final_rank.foundation.common import rank, standard
from learner import scout
from nominate.select import combine
from pick.selection import exchange
from prepare import cache
from ranking import test_days
from recourse import analogues, budget


def propose(day, n, position):
    days = [day] if day < 5 else test_days
    columns = ['category', 'prob_mean', 'prob_std', 'pctr', 'user_item_views_7d']
    rows = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=columns)
                      for d in days], ignore_index=True)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    slots = np.arange(len(n))
    edge = start[:, None] + np.minimum(np.arange(5, 10), n[:, None] - 1)
    near = np.lexsort((position, group))[edge]
    far = position > 20

    def norm(x):
        return standard(x, n).clip(-4, 4)

    base, signal, segment = budget.support(day, n, position)
    weights = np.array([.4, -.2, -.25, .2])[segment]
    thresholds = np.array([.3, .3, .1, 0.])[segment]
    price = base + weights[group] * signal
    tag = np.load(analogues.folder / f'{day}.npy')
    history = base + .35 * norm(tag)
    high = rows.prob_mean.to_numpy()[start] > .15
    parts = rows.category.to_numpy()[start] == 10
    seen = np.maximum.reduceat(rows.user_item_views_7d.fillna(0).to_numpy(), start) > 0
    cold = ~high & ~parts & ~seen & (rows.prob_std.to_numpy()[start] < .03)
    ctr = norm(rows.pctr) * .4
    six = norm(np.load(cache / f'sixth/nets/view_3_{day}.npy')[:, 0])
    seven = norm(np.load(cache / f'seventh/retriever/recall_6_{day}.npy')[:, 0])
    scores = np.load(scout.folder / f'scout_3_{day}.npy')
    plain, proxy, _, tail, duel, drop, single = (norm(v).astype('f') for v in scores.T)
    weak = norm(drop + duel + plain)
    missing = norm(tail + duel + single) - .5 * proxy
    lower = drop - ctr
    rules = [
        (n > 20, price, price, None, thresholds),
        (cold, missing, seven, 18, 25),
        (cold, lower, lower, 18, 25),
        (high & ~parts, lower, lower, 3, 15),
        (cold, six - ctr, weak, 10, 24),
        (parts, duel - ctr, weak, 5, 20),
        (parts | seen, tail - .5 * proxy, -position, 5, 20),
        (np.maximum.reduceat(np.abs(tag), start) > 0, history, -position, None, 0.),
    ]
    for eligible, signal, guard, best, worst in rules:
        priority = rank(norm(signal) if best is not None else signal, n)
        order = np.lexsort((priority, ~far, group))
        take = order[start]
        remove = near[slots, guard[near].argmin(1)]
        eligible = eligible & (n > 20)
        if best is None:
            incoming = eligible
            accepted = incoming & (signal[take] - signal[remove] > worst)
        else:
            incoming = eligible & (priority[take] <= best)
            accepted = incoming & (priority[remove] > worst)
        yield take, remove, eligible, incoming, accepted, order, signal, priority


def replay(n, position, proposals, level):
    price = net = previous = position
    used = n <= 20
    for i, proposal in enumerate(proposals):
        take, remove = proposal[:2]
        ok = proposal[level]
        if i == 0:
            price = exchange(position, take, remove, ok)
        elif i == 7:
            previous = exchange(position, take, remove, ok)
        else:
            net = exchange(net, take, remove, ok & ~used)
            used |= ok
    return combine(n, position, price, net, previous)

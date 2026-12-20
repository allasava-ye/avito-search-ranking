import numpy as np
import pandas as pd

from final_rank.foundation.common import rank, standard
from metric import sizes
from nominate.groups import select
from pick.selection import exchange, order as previous
from prepare import cache
from ranking import test_days
from retriever.promote import promote


def specialists(day, n, position, weight=.4, margin=.3):
    days = [day] if day < 5 else test_days
    rows = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=['category', 'pctr'])
                      for d in days], ignore_index=True)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    raw = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = raw[np.lexsort((-raw, group))[start[group] + position - 1]]

    def norm(x):
        return standard(x, n).clip(-4, 4)

    ctr = norm(rows.pctr).astype('f')
    text = norm(np.load(cache / f'step6/semantic_{day}.npy').mean(0).mean(1)).astype('f')
    views = norm(np.load(cache / f'sixth/nets/view_3_{day}.npy')[:, 1]).astype('f')
    outside = (1 - weight) * base + weight * norm(text - .5 * ctr)
    inside = .6 * base + .4 * norm(views - .5 * ctr)
    take = np.lexsort((-outside, position <= 10, group))[start]
    tail = (position >= 6) & (position <= 10)
    drop = np.lexsort((inside, ~tail, group))[start]
    parts = rows.category.to_numpy()[start] == 10
    use = parts & (n > 10) & (outside[take] - outside[drop] > margin)
    return exchange(position, take, drop, use)


def combine(n, base, *lists):
    current = base.copy()
    group = np.repeat(np.arange(len(n)), n)
    for proposal in lists:
        conflict = (current != base) & (proposal != base)
        skip = np.maximum.reduceat(conflict, n.cumsum() - n)
        take = ~skip[group] & (proposal != base)
        current[take] = proposal[take]
    assert np.array_equal(rank(-current, n), current)
    return current


def order(day, frame, count, cached):
    n = sizes(frame.search_id)
    base = previous(day, frame, count, cached)[-1]
    graph = select(day, n, base)
    recall = promote(day, n, base)
    parts = specialists(day, n, base)
    both = combine(n, base, graph, recall)
    result = combine(n, base, graph, recall, parts)
    assert np.array_equal(result <= 5, base <= 5) and np.all(result[base <= 5] == base[base <= 5])
    return base, graph, recall, both, result

import numpy as np

from learner import scout
from metric import sizes
from nominate.select import combine, order as previous
from recourse import analogues, budget


def order(day, frame, count, cached):
    n = sizes(frame.search_id)
    base = previous(day, frame, count, cached)[-1]
    peers = budget.select(day, n, base)
    net = scout.select(day, n, base)
    history = analogues.select(day, n, base)
    both = combine(n, base, peers, net)
    result = combine(n, base, peers, net, history)
    promoted = (result <= 10) & (base != result)
    assert np.all((base[promoted] > 20) & (result[promoted] >= 6))
    assert np.all(result[base <= 5] == base[base <= 5])
    return base, peers, net, history, both, result

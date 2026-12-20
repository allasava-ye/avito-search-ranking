import numpy as np

from final_rank.foundation.common import rank
from taste import affinity, balance, match, preferences


def prepare(day, n, position, seeds=(0, 1, 2)):
    return (preferences.context(day, n, position), balance.context(day, n, position),
            affinity.signals(day, n, position, seeds), match.context(day, n, position))


def merge(n, position, current, other):
    group = np.repeat(np.arange(len(n)), n)
    index = np.lexsort((position, group))
    partner = index[(n.cumsum() - n)[group] + other - 1]
    busy = current != position
    free = (other != position) & ~busy & ~busy[partner]
    return np.where(free, other, current)


def apply(n, position, data, policy='mixed', mode='near', scale=1., shift=0., gate=1.9):
    history, groups, estimates, anchors = data
    pref = preferences.apply(n, position, history, scale=scale, shift=shift)
    neighbors = balance.apply(n, position, groups, policy, scale, shift, gate)
    inside = affinity.apply(n, position, estimates, pref, mode, scale, shift)
    seen = match.apply(n, position, pref, anchors, weight=.2 * scale, margin=shift)
    combined = merge(n, position, pref, neighbors)
    selected = merge(n, position, combined, inside)
    result = merge(n, position, selected, seen)
    assert np.array_equal(rank(-result, n), result)
    assert np.all(result[position > 20] == position[position > 20])
    assert np.all(position[result == 1] <= 5)
    return pref, neighbors, combined, selected, result


def select(day, n, position):
    return apply(n, position, prepare(day, n, position))

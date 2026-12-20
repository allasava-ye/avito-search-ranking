import numpy as np
import stage5
import stage8
from experiments import call
from metric import sizes
from nominate.select import combine
from ranking import check_days
from recourse.ranking import order as previous
from recovery import offer, style


count = 3


conservative = False


extended = False


def train(archive, cached, check):
    stage8.train(archive, cached, check)
    days = (*check_days, 8) if check else [8]
    missing = [d for d in days if not cached or
               any(not (offer.folder / f'pair_{k}_{d}.npy').is_file() for k in range(count))]
    if missing:
        call('-m', 'recovery.margins', count, *missing)


def order(day, frame, cached):
    n = sizes(frame.search_id)
    seven, *_, eight = previous(day, frame, stage5.count, cached)
    proposed = style.select(day, n, eight, extended)
    conflict = np.maximum.reduceat((seven != eight) & (proposed != eight), n.cumsum() - n)
    neighbors = np.where(np.repeat(conflict, n), eight, proposed)
    pairs = offer.select(day, n, eight, seven, seeds=range(count), conservative=conservative)
    result = combine(n, eight, neighbors, pairs)
    take = (eight > 10) & (result <= 10)
    assert np.all((eight[take] > 20) & (seven[take] > 20) & (result[take] >= 6))
    assert np.all(result[eight <= 5] == eight[eight <= 5])
    assert np.all(result[seven != eight] == eight[seven != eight])
    return seven, eight, neighbors, pairs, result

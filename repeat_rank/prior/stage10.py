import numpy as np
import stage9
from experiments import call
from metric import sizes
from nominate.select import combine
from outside import attributes, guard, shadow, timing
from outside.pool import masks
from ranking import check_days


def train(archive, cached, check):
    stage9.train(archive, cached, check)
    days = (*check_days, 8) if check else [8]
    missing = [d for d in days if not cached or not (attributes.folder / f'attributes_{d}.npy').is_file()]
    if missing:
        call('-m', 'outside.attributes', *missing)


def order(day, frame, cached):
    n = sizes(frame.search_id)
    seven, eight, *_, nine = stage9.order(day, frame, cached)
    eligible, protected, first = masks(day, n, seven, eight, nine)
    neighbors = shadow.select(day, n, nine, eligible, protected, 'simple')
    words = guard.cautious(day, n, nine, eligible, protected)
    both = combine(n, nine, neighbors, words)
    age = timing.select(n, nine, eligible, protected, timing.context(day, n, nine))
    result = combine(n, nine, both, age)
    take = (nine > 10) & (result <= 10)
    assert eligible[take].all() and (result[take] >= 6).all()
    assert np.all(result[protected] == nine[protected])
    assert np.all(result[nine <= 5] == nine[nine <= 5])
    return nine, neighbors, words, both, result

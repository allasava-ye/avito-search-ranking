import numpy as np
import stage11
from metric import sizes
from leader import select
from leader.common import promote


def order(day, frame, cached):
    n = sizes(frame.search_id)
    base = stage11.order(day, frame, cached)[-1]
    inputs = select.prepare(day, n, base, cached)
    choices = select.select(n, base, inputs)
    predictions = [promote(n, base, choice) for choice in choices]
    result = predictions[-1]
    assert np.array_equal(base[base > 5], result[base > 5])
    return (base, *predictions)

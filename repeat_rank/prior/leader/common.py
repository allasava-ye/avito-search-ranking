import numpy as np

from metric import discount
from prepare import cache

folder = cache / 'twelfth'


def indices(n, position, width=5):
    group = np.repeat(np.arange(len(n)), n)
    slots = (n.cumsum() - n)[:, None] + np.minimum(np.arange(width), n[:, None] - 1)
    return np.lexsort((position, group))[slots]


def promote(n, position, choice):
    assert np.all((0 <= choice) & (choice < np.minimum(n, 5)))
    top = indices(n, position)
    a, b = top[:, 0], top[np.arange(len(n)), choice]
    result = position.copy()
    result[a], result[b] = position[b], position[a]
    return result

import numpy as np

from final_rank.foundation.common import active, standard
from leader.common import indices
from prepare import cache
from ranking import test_days


def context(day, n, position):
    days = [day] if day < 5 else test_days
    price = np.concatenate([active(d, 'price').price.to_numpy() for d in days])
    top = indices(n, position)
    prior = standard(np.load(cache / f'step5/new_{day}.npy'), n).clip(-3, 3).astype('f')
    low = standard(price < 100, n).clip(-3, 3).astype('f')
    return top, prior[indices(n, -prior)], low[top]


def apply(n, position, data, scale=1., shift=0.):
    top, base, low = data
    value = base - .15 * scale * low
    best = value.argmax(1)
    rows = np.arange(len(n))
    move = (n >= 35) & (value[rows, best] - value[:, 0] > .075 + shift)
    first, other = top[move, 0], top[move, best[move]]
    changes = position.copy()
    changes[first], changes[other] = position[other], position[first]
    return changes

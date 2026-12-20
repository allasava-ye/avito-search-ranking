import numpy as np
import pandas as pd

from final_rank.foundation.common import standard
from prepare import cache
from ranking import test_days


def context(day, n, position):
    days = [day] if day < 5 else test_days
    columns = ['category', 'prob_mean', 'pctr', 'sem_cos']
    raw = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=columns)
                     for d in days], ignore_index=True)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    slots = start[:, None] + np.minimum(np.arange(5), n[:, None] - 1)
    top = np.lexsort((position, group))[slots]
    base = np.load(cache / f'step5/new_{day}.npy')
    prior = standard(base, n).clip(-4, 4).astype('f')[np.lexsort((-base, group))[slots]]

    def norm(x):
        return standard(x, n).clip(-4, 4).astype('f')[top]

    def values(path, columns):
        total = np.zeros((len(position), len(columns)), 'f')
        count = 3 if '{}' in path else 1
        for k in range(count):
            name = path.format(k) + f'_{day}.npy'
            total += np.load(cache / name, mmap_mode='r')[:, columns].astype('f')
        return [norm(col) for col in (total / count).T]

    view, proxy, click = values('sixth/nets/view_3', [0, 2, 3])
    recall, multi = values('seventh/retriever/recall_6', [0, 3])
    scout, rank = values('eighth/learner/scout_3', [0, 1])
    point, estimate = values('ninth/pair9/pair_{}', [0, 3])
    common, place, interest = values('eleventh/taste/choice_{}', [0, 5, 6])
    popularity = np.mean([click, multi, interest, norm(raw.pctr.fillna(0))], axis=0)
    action = np.mean([view, recall, scout, point, common], axis=0)
    expected = np.mean([rank, estimate, place, proxy], axis=0)
    category = raw.category.to_numpy()[start]
    hot = raw.prob_mean.to_numpy()[start] > .15
    meaning = norm(raw.sem_cos.fillna(0))
    return prior, [
        (n <= 20, popularity, 1., .3, 5),
        (category == 27, action - expected, .3, .1, 5),
        (hot & (category != 27) & (n > 20), view - .7 * proxy, .4, .2, 2),
        (~hot, meaning, .1, .15, 5),
        (n <= 20, scout - .8 * rank, .5, .2, 5)
    ]


def choose(n, position, data, scale=1., shift=0.):
    prior, rules = data
    result = np.zeros(len(n), dtype=int)
    rows = np.arange(len(n))
    for group, signal, weight, margin, limit in rules:
        score = prior[:, :limit] + weight * scale * signal[:, :limit]
        score[n[:, None] <= np.arange(limit)] = -np.inf
        pick = score.argmax(1)
        accept = score[rows, pick] - score[:, 0] > margin + shift
        active = group & accept & (result == 0)
        result[active] = pick[active]
    return result

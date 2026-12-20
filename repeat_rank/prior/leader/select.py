from itertools import product

import numpy as np

from experiments import call
from final_rank.foundation.common import rank
from leader import titles, votes
from leader.common import folder, indices
from prepare import cache


def prepare(day, n, position, cached):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f'base_{day}.npy'
    paths = [folder / f'duel_{k}_{day}.npy' for k in range(8)]
    if not cached or not path.exists() or not np.array_equal(np.load(path), position) or not all(p.is_file() for p in paths):
        np.save(path, position)
        call('-m', 'leader.duel', 0, len(paths), day)
    models = np.stack([np.load(p) for p in paths])
    prior = np.load(cache / f'step5/new_{day}.npy')
    old = rank(prior, n)[indices(n, position)[:, 0]] == 1
    return titles.context(day, n, position), votes.context(day, n, position), old, models


def select(n, position, inputs, title_weight=1.1, weight=1.1, shift=.025, start=None):
    text, ensemble, old, models = inputs
    a = titles.choose(n, position, text, title_weight, .1 + shift)
    b = votes.choose(n, position, ensemble, weight, shift)
    logits = (models if start is None else models[start:start + 4]).mean(0)
    margin = logits - logits[:, :1]
    strength = margin[:, :, :3].mean(2)
    versus = margin[:, :, 4:7].mean(2)
    both = (strength + versus) * .5
    gap = text[0][:, :1] - text[0]
    row = np.arange(len(n))

    def pick(signal, mask, cutoff, second=False):
        score = 2 * weight * signal - gap
        score[np.arange(5) >= n[:, None]] = -np.inf
        best = score.argmax(1)
        eligible = best == 1 if second else best > 1
        return best * (mask & eligible & (score.max(1) > cutoff + shift))

    short = pick(margin[:, :, 6], n <= 20, 0.)
    deep = pick(margin[:, :, 3], old, .1)
    direct = pick(both, ~old, .5, True)
    choose_a = (b == 0) | ((a > 0) & (both[row, a] > both[row, b]))
    merged = np.where(choose_a, a, b)
    result = np.where(short, short, np.where(merged, merged, deep + direct))
    ordinary = (versus - gap - np.where(np.arange(5) < n[:, None], 0., 1.e4)).argmax(1)
    return a, b, ordinary, np.where(b, b, a), merged, result


def stability(n, position, inputs):
    for left, right, cut, start in product([.9, 1., 1.1], [.9, 1., 1.1], [-.025, 0., .025], [None, 0, 4]):
        pick = select(n, position, inputs, left, right, cut, start)[-1]
        yield left, right, cut, 'all' if start is None else str(start), pick

import sys

import numpy as np

from final_rank.foundation.common import active, standard
from metric import ideal, sizes
from pick.selection import exchange
from prepare import cache
from ranking import test_days

folder = cache / 'eighth/analogues'


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(.001)


def encode(day, train):
    data = active(day, 'price category')
    n = sizes(data.search_id)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    price = np.log1p(data.price.fillna(0).to_numpy('f'))
    with np.load(cache / 'step6/basis.npz') as basis:
        transform = basis['axes'][:, :72] * basis['scales'][:72]
        mean = basis['mean']
    with np.load(cache / f'step6/text_{day}.npz') as arrays:
        title = unit((arrays['t'].astype('f') - mean) @ transform)[arrays['ix']]
        query = unit((arrays['q'].astype('f') - mean) @ transform)
    center = unit(np.add.reduceat(title, start, axis=0))
    category = data.category.to_numpy()[start]
    level = np.add.reduceat(price, start) / n.astype('f')
    context = np.hstack([.8 * query, .6 * center])
    if not train:
        return n, start, context, category, level, title, center
    y = data.target.to_numpy()
    idx = np.flatnonzero(y > 0)
    row = group[idx]
    prior = np.load(cache / (f'step6/proxy_{day}.npy' if day < 2 else f'step5/new_{day}.npy'))
    score = np.exp(prior.astype('f').clip(-3, 3) * .65)
    share = score / np.add.reduceat(score, start)[group]
    expected = np.add.reduceat(title * share[:, None], start, axis=0)
    utility = (y[idx] / ideal(y, n)[row]).astype('f')
    return context[row], category[row], level[row], unit(title[idx] - expected[row]), utility


def estimate(day, history, count=32):
    contexts, categories, levels, vectors, utility = history
    n, start, context, cat, level, title, center = encode(day, False)
    out = np.zeros(len(title), 'f')
    requests = np.flatnonzero((cat == 10) & (n > 20))
    for j in range(0, len(requests), 96):
        rows = requests[j:j + 96]
        match = context[rows] @ contexts.T - .14 * (cat[rows, None] != categories)
        match -= .075 * abs(level[rows, None] - levels).clip(max=4)
        ix = np.argpartition(-match, count, axis=1)[:, :count]
        best = np.take_along_axis(match, ix, axis=1)
        w = np.exp((best - best.max(1, keepdims=True)) * 8) * utility[ix]
        w /= w.sum(1, keepdims=True).clip(.01)
        pad = np.arange(n[rows].max())
        mask = pad < n[rows, None]
        cand = start[rows, None] + np.minimum(n[rows, None] - 1, pad)
        residual = unit(title[cand] - center[rows, None]) @ vectors[ix].transpose(0, 2, 1)
        out[cand[mask]] = (residual * w[:, None, :]).sum(2)[mask]
    return out


def build(day):
    history = [np.concatenate(a) for a in zip(*(encode(k, True) for k in range(min(5, day - 1))))]
    days = [day] if day < 5 else test_days
    score = np.concatenate([estimate(d, history) for d in days])
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f'{day}.npy', score)
    print('аналоги', day, len(score), flush=True)


def select(day, n, position, weight=.35, margin=0.):
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    x = np.load(folder / f'{day}.npy')
    prior = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = prior[np.lexsort((-prior, group))[start[group] + position - 1]]
    value = base + weight * standard(x, n).clip(-4, 4)
    take = np.lexsort((-value, position <= 20, group))[start]
    drop = np.lexsort((position, group))[start + np.minimum(9, n - 1)]
    active_rows = np.maximum.reduceat(np.abs(x), start) > 0
    use = (n > 20) & active_rows & (value[take] - value[drop] > margin)
    return exchange(position, take, drop, use)


if __name__ == '__main__':
    for day in map(int, sys.argv[1:]):
        build(day)

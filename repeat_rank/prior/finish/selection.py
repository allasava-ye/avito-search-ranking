import numpy as np
import pandas as pd

from final_rank.foundation.common import rank, standard
from final_rank.replacement import rerank
from metric import sizes
from prepare import cache
from ranking import test_days

folder = cache / 'fifth'


def place(current, group, keep, score):
    indices = np.flatnonzero(keep)
    source = indices[np.lexsort((current[indices], group[indices]))]
    dest = indices[np.lexsort((current[indices], -score[indices], group[indices]))]
    result = current.copy()
    result[dest] = current[source]
    return result


def revise(n, base, original, z, net, scale, features):
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    limit = base <= 10
    level = features.prob_mean.to_numpy()
    seen = np.maximum.reduceat(features.user_item_views_7d.to_numpy(), start)[group] > 0
    special = features.category.to_numpy() == 10
    uncertain = (level < 0.15) & (features.prob_std.to_numpy() < 0.03) & ~seen & ~special
    steady = (level > 0.15) & ~special & (base >= 4)
    adjusted = place(base, group, limit & steady, z + 0.12 * scale / scale.std())
    weight = np.where(special, 0.4, 0.3)
    change = (special & (base == original)) | (uncertain & (base > 1))
    return place(adjusted, group, limit & change, (1 - weight) * z + weight * net)


def promote(n, base, order, z, net):
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    index = np.arange(len(group))
    score = 0.5 * (net + z)
    outside = (base > 10) & (rank(net, n) <= 3)
    inside = (base >= 6) & (base <= 10)
    best = np.maximum.reduceat(np.where(outside, score, -np.inf), start)
    weakest = np.minimum.reduceat(np.where(inside, score, np.inf), start)
    valid = best - weakest > 0.45
    take = np.minimum.reduceat(np.where(outside & (score == best[group]), index, len(index)), start)[valid]
    drop = np.minimum.reduceat(np.where(inside & (score == weakest[group]), index, len(index)), start)[valid]
    assert np.array_equal(group[take], group[drop])
    result = order.copy()
    result[take], result[drop] = order[drop], order[take]
    return result


def forecast(day, frame, count, cached=True):
    n = sizes(frame.search_id)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    _, base = rerank(day, frame, cached=cached)
    score = np.load(cache / f'step5/new_{day}.npy')
    original = rank(score, n)
    idx = np.lexsort((-score, group))
    z = standard(score[idx[start[group] + base - 1]], n)
    net = standard(np.load(folder / f'neural/avg_{count}_{day}.npy'), n).clip(-4, 4)
    scale = np.load(folder / f'regime/old_{day}.npy').astype(float)
    cols = ['category', 'prob_mean', 'prob_std', 'user_item_views_7d']
    stages = [day] if day < 5 else test_days
    features = pd.concat(
        [pd.read_parquet(cache / f'step6/features_{k}.parquet', columns=cols) for k in stages], ignore_index=True
    )
    assert len(net) == len(base) == len(scale) == len(features)
    order = revise(n, base, original, z, net, scale, features)
    result = promote(n, base, order, z, net)
    assert np.array_equal(rank(-result, n), result)
    assert np.max(np.add.reduceat(((base > 10) & (result <= 10)).astype(int), start)) <= 1
    return base, order, result

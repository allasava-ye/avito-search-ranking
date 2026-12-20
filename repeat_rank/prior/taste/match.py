import numpy as np

from final_rank.foundation.common import active, standard
from nominate.groups import unit
from prepare import cache
from ranking import test_days


def context(day, n, position):
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    loc = np.minimum(np.arange(5), n[:, None] - 1)
    top = np.lexsort((position, group))[start[:, None] + loc]
    raw = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = raw[np.lexsort((-raw, group))[start[:, None] + loc]]
    with np.load(cache / 'step6/basis.npz') as basis:
        transform = basis['axes'][:, :96] * basis['scales'][:96]
        mean = basis['mean']

    def orthogonal(x, query):
        v = unit((x.astype('f') - mean) @ transform)
        return unit(v - (v * query).sum(-1, keepdims=True) * query)

    score = np.zeros_like(top, dtype='f')
    seen = np.zeros_like(top, dtype=bool)
    offset = 0
    for d in [day] if day < 5 else test_days:
        frame = active(d, 'user_item_views_7d user_item_hours_since_view price')
        count = frame.user_item_views_7d.fillna(0).to_numpy('f')
        hours = frame.user_item_hours_since_view.fillna(500).to_numpy('f')
        price = np.log1p(frame.price.fillna(0).to_numpy('f'))
        with np.load(cache / f'step6/text_{d}.npz') as text:
            idx, title, query = text['ix'], text['t'], text['q']
        row = slice(offset, offset + len(query))
        first = start[offset]
        items = top[row] - first
        viewed = np.flatnonzero(count > 0)
        slate = group[first + viewed] - offset
        near = items[slate]
        q = unit((query[slate].astype('f') - mean) @ transform)
        x = orthogonal(title[idx[near]], q[:, None])
        y = orthogonal(title[idx[viewed]], q)
        similarity = (x * y[:, None]).sum(-1)
        cost = price[near] - price[viewed, None]
        value = np.exp(2 * (similarity - 1) - .5 * abs(cost))
        weight = np.log1p(count[viewed]) / np.sqrt(1 + hours[viewed] / 24)
        w = weight[:, None] * (near != viewed[:, None])
        size = np.zeros_like(items, dtype='f')
        total = np.zeros_like(items, dtype='f')
        np.add.at(size, slate, w)
        np.add.at(total, slate, value * w)
        raw_score = total / size.clip(.001)
        valid = (size > 0) & (n[row, None] > np.arange(5))
        num = valid.sum(1).clip(1)
        center = (raw_score * valid).sum(1) / num
        delta = (raw_score - center[:, None]) * valid
        score[row] = delta / np.sqrt((delta ** 2).sum(1) / num).clip(.02)[:, None]
        seen[row] = count[items] > 0
        offset += len(query)
        del title, query
    assert offset == len(n)
    return top, base, score, seen


def apply(n, position, current, data, weight=.2, margin=0.):
    top, base, similarity, viewed = data
    valid = (position[top] == current[top]) & ~viewed
    valid &= (n[:, None] > np.arange(5)) & (np.arange(5) >= 2)
    score = base + weight * similarity
    rows = np.arange(len(n))
    k = np.argmax(np.where(valid, score, -np.inf), axis=1)
    keep = valid[:, 2] & (k > 2) & (score[rows, k] > score[:, 2] + margin)
    result = current.copy()
    i, j = top[keep, 2], top[keep, k[keep]]
    result[i], result[j] = current[j], current[i]
    return result


def refine(day, n, position, current, weight=.2, margin=0.):
    return apply(n, position, current, context(day, n, position), weight, margin)

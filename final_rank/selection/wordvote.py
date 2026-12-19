import gc
import re
import sys
from functools import lru_cache

from base6 import Batch, active, dayparts, file, history, np, root, sizes, standard
from sklearn.feature_extraction import FeatureHasher

from lexical import fold, stop

token = re.compile(r'[а-яa-z0-9]+')
numbers = re.compile(r'[0-9]')
dim = 2**19
lengths = [10.0, 55.0, 220.0]


@lru_cache(maxsize=60000)
def parts(s):
    v = token.findall(s.lower().replace('ё', 'е').replace('[скрыто]', ' '))
    return tuple(fold(t) for t in v if t not in stop and (len(t) > 1 or t.isdigit()))


def traits(title, q, c, style):
    a = parts(title)
    match = set(a)
    u = q.intersection(match)
    rest = match - q
    if style == 'item':
        x = ['t' + v for v in match]
        x.extend('c' + str(c) + '|' + v for v in match)
        x.extend('b' + v + '|' + w for v, w in zip(a, a[1:]))
        x.extend('s' + v[:4] for v in rest if len(v) > 5)
        if a:
            x += ['f' + a[0], 'l' + a[-1]]
        return x
    x = ['r' + v for v in rest]
    x += ['q' + v for v in q - match]
    x += ['m' + v for v in u]
    x += ['e' + v[:4] for v in rest if len(v) > 5]
    x += ['d' + numbers.sub('0', v) for v in rest if numbers.search(v)]
    x += ['b' + v + '|' + w for v, w in zip(a, a[1:]) if v in rest or w in rest]
    if a:
        x.append('a' + a[0] + str(int(a[0] in q)))
        x.append('z' + a[-1] + str(int(a[-1] in q)))
    return x


def matrix(d, style):
    a = active(d, 'title query category')
    n = sizes(a.search_id)
    q = a['query'].iloc[n.cumsum() - n].fillna('').tolist()
    t = a.title.fillna('').tolist()
    c = a.category.to_numpy()

    def docs():
        start = 0
        for j, k in enumerate(n):
            key = set(parts(q[j]))
            for i in range(start, start + k):
                yield traits(t[i], key, c[i], style)
            start += k

    x = FeatureHasher(n_features=dim, input_type='string', dtype=np.float32, alternate_sign=False).transform(docs())
    x.data[:] = 1.0
    return x


def prepare(d, style):
    batch = Batch(d)
    mean = np.add.reduceat(batch.u, batch.s)[batch.g] / batch.n[batch.g]
    target = np.column_stack((batch.u - mean, mean)).astype('f')
    m = matrix(d, style)
    np.save(file(d, 'stats_' + style), m.T @ target)
    return m


def score(d, style, m):
    moments = sum(np.load(file(k, 'stats_' + style)) for k in history(d))
    grad, hess = moments.T
    weights = np.column_stack([grad / (hess + k) for k in lengths]).clip(-0.7, 0.7)
    if m is None:
        return np.concatenate([matrix(k, style) @ weights for k in dayparts(d)])
    return m @ weights


def run(d):
    both = []
    for style in ['item', 'context']:
        m = prepare(d, style) if d < 5 else None
        if d >= 2:
            batch = Batch(d)
            raw = score(d, style, m)
            both.append(np.mean([standard(v, batch.n) for v in raw.T], axis=0).clip(-2.5, 2.5))
        del m
        gc.collect()
    if d >= 2:
        out = batch.z + 0.24 * np.mean(both, axis=0)
        np.savez(root / f'copy_{d}.npz', combo_plain=out.astype('f'))


if __name__ == '__main__':
    for day in map(int, sys.argv[1:]):
        run(day)

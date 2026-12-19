import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

from final_rank.foundation.common import rank
from final_rank.pair_features import ids, raw_features, z
from metric import ideal
from prepare import cache

folder = cache / 'duels'


def read(day):
    frame = pd.read_parquet(cache / f'day_{day}.parquet', dtype_backend='pyarrow')
    if day < 5:
        active = frame.groupby('search_id', sort=False).target.transform('max') > 0
        frame = frame.loc[active].reset_index(drop=True)
    return frame


def features(day):
    path = folder / f'features_{day}.npz'
    if not path.exists():
        frame = read(day)
        y = frame.pop('target').to_numpy(dtype=float)
        data = raw_features(frame)
        np.savez(path, **data, y=y)
        return data, y
    with np.load(path) as arrays:
        data = dict(arrays)
    y = data.pop('y')
    return data, y


def fit(x, y):
    model = CatBoostRegressor(
        iterations=155,
        learning_rate=0.105,
        depth=6,
        l2_leaf_reg=6,
        loss_function='Poisson',
        random_seed=217,
        verbose=False,
        allow_writing_files=False,
        border_count=64,
        thread_count=4,
    )
    return model.fit(x, y)


def predict(model, x):
    return model.predict(x, prediction_type='RawFormulaVal', thread_count=4)


def target(data, y):
    n = data['n']
    return y / np.repeat(ideal(y, n), n)


def sample(day):
    path = folder / f'sample_{day}.npz'
    if path.exists():
        with np.load(path) as arrays:
            return arrays['x'], arrays['diff']
    data, y = features(day)
    folds = np.repeat(data['query'] % 4, data['n'])
    score = np.empty(len(y))
    truth = target(data, y)
    x = data['x']
    for k in range(4):
        train = folds != k
        score[~train] = predict(fit(x[train], truth[train]), x[~train])
    pairs, diff = Slate(data, score).sampled(day, y)
    np.savez(path, x=pairs, diff=diff)
    return pairs, diff


def baseline(days):
    x, y = [], []
    for day in days:
        data, labels = features(day)
        x.append(data['x'])
        y.append(target(data, labels))
    return fit(np.vstack(x), np.concatenate(y))


class Slate:
    def __init__(self, v, u):
        self.n = n = v['n']
        self.s, self.g = ids(n)
        self.rank = r = rank(u, n)
        self.location, self.title = v['location'], v['title']
        x = dict(zip(v['names'], v['x'].T))
        columns = (
            'prob price age budget abs_budget history share last cat_last similarity sorted partial '
            'overlap missing extra matched z_prob z_price z_age z_abs_budget z_share '
            'peer_p peer_age peer_price closest density dominated batch fresh near_seen'
        ).split()
        self.rel = np.column_stack([x[k] for k in columns]).astype('f')
        self.side = np.column_stack(
            [u, r, z(u, n), x['prob'], x['age'], x['history'], x['similarity'], x['z_price'], x['peer_n']]
        ).astype('f')
        self.context = np.column_stack(
            [x[k] for k in 'category length qlen views seen sd_prob sd_price sd_age sd_share sd_similarity'.split()]
        )

    def pair_x(self, i, j):
        a, b = self.side[i], self.side[j]
        return np.column_stack(
            [
                a,
                b,
                a[:, 0] - b[:, 0],
                a[:, 1] - b[:, 1],
                a[:, 2] - b[:, 2],
                self.rel[i] - self.rel[j],
                self.context[i],
                self.location[i] == self.location[j],
                self.title[i] == self.title[j],
            ]
        ).astype('f')

    def sampled(self, d, y):
        rng = np.random.default_rng(445 + d)
        sel = np.nonzero(self.n > 10)[0]
        order = np.lexsort((self.rank, self.g))

        def rand(m, low, high):
            return rng.integers(low, np.broadcast_to(high, (m, len(sel))))

        size = self.n[sel]
        a = np.vstack([rand(16, 10, np.minimum(size, 17)), rand(16, 10, size), rand(12, 0, size)])
        b = np.vstack([rand(16, 5, 10), rand(16, 0, 10), rand(12, 0, size)])
        i, j = order[self.s[sel] + a], order[self.s[sel] + b]
        flip = rng.random(i.shape) < 0.5
        i, j = np.where(flip, j, i), np.where(flip, i, j)
        i, j = i[i != j], j[i != j]
        diff = (y[i] - y[j]) / ideal(y, self.n)[self.g[i]]
        return self.pair_x(i, j), diff


def train_pairs(days):
    parts = [sample(k) for k in days]
    x = np.concatenate([a for a, _ in parts])
    diff = np.concatenate([b for _, b in parts])
    del parts
    opts = dict(
        learning_rate=0.095,
        depth=5,
        iterations=110,
        border_count=48,
        l2_leaf_reg=12,
        random_seed=883,
        allow_writing_files=False,
        verbose=False,
        thread_count=4,
    )
    val = CatBoostRegressor(loss_function='Poisson', **opts)
    val.fit(x, diff.clip(min=0))
    prob = CatBoostClassifier(**opts).fit(x, diff > 0)
    return val, prob

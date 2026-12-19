import lightgbm as lgb
import numpy as np
import pandas as pd

from common import ideal, rank, standard
from data import single


def augment(x, n, base):
    g = np.repeat(np.arange(len(n)), n)
    start = n.cumsum() - n
    pos = rank(base, n)
    z = standard(base, n).clip(-4, 4)
    order = np.lexsort((pos, g))
    ten = order[start + np.minimum(n - 1, 9)]
    head = order[start]
    extra = dict(old=z, ordinal=pos, relative=pos / n[g],
                 distance=z - z[ten[g]], spread=(z[head] - z[ten])[g])
    for name in ('prob_z', 'cost_z', 'fresh_z', 'sem_cos_std', 'cross_std',
                 'txt_tri_std', 'txt_num_cover', 'w_precision', 'path_missing', 'hist_close'):
        v = x[name].to_numpy(dtype=float)
        extra['difference_' + name] = v - v[ten[g]]
        extra['first_' + name] = v - v[head[g]]
        extra['surprise_' + name] = standard(v, n) - z
    for name in ('pctr', 'sem_cos', 'cross', 'txt_tri', 'w_precision', 'txt_num_cover',
                 'hist_close', 'price', 'age'):
        v = x[name].to_numpy(dtype=float)
        if name in ('hist_close', 'price', 'age'):
            v = -v
        u = np.nan_to_num(v, nan=-1e6)
        top = np.maximum.reduceat(np.where(pos > 20, u, -1e8), start)[g]
        extra['top_' + name] = u >= top
        extra['lead_' + name] = u - top
    return pd.concat([x, pd.DataFrame(extra, dtype='f')], axis=1)


def examples(day):
    frame, n, x = single(day)
    y = frame.target.to_numpy()
    start = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    gain = y / ideal(y, n)[g]
    q = frame['query'].iloc[start].fillna('').str.lower().str.replace('ё', 'е')
    fold = pd.util.hash_pandas_object(q.str.split().str.join(' '), index=False).to_numpy()[g] % 4
    pred = np.zeros(len(y))
    params = dict(objective='cross_entropy', num_leaves=14, min_data_in_leaf=150,
                  learning_rate=.087, max_bin=63, feature_fraction=.71, force_col_wise=True,
                  verbosity=-1, num_threads=2, seed=423, lambda_l2=2.)
    for k in range(4):
        train = fold != k
        model = lgb.train(params, lgb.Dataset(x.loc[train], label=gain[train]), num_boost_round=77)
        pred[~train] = model.predict(x.loc[~train], raw_score=True, num_threads=1)
    pos = rank(pred, n)
    click = y > 0
    first = np.minimum.reduceat(np.where(click, pos, len(y)), start)[g]
    labels = pd.DataFrame(dict(pos=pos, active=click, gain=gain, rescue=click & (first > 10),
                               far=click & (first > 20)))
    return augment(x, n, pred), labels


def train(samples):
    features, labels = [pd.concat(block, ignore_index=True) for block in zip(*samples)]
    params = dict(num_threads=1, learning_rate=.087, num_leaves=8, min_data_in_leaf=150,
                  feature_fraction=.66, seed=511, lambda_l2=2.5, max_bin=47,
                  force_col_wise=True, verbosity=-1, objective='cross_entropy')
    models = []
    for lo, label in [(20, 'gain'), (7, 'gain'), (10, 'active'), (10, 'rescue'), (20, 'far')]:
        rows = labels.pos > lo
        data = lgb.Dataset(features.loc[rows], label=labels.loc[rows, label].to_numpy(dtype=float))
        models.append(lgb.train(params, data, num_boost_round=49))
    return models

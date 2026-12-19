import lightgbm as lgb
import numpy as np
from rapidfuzz import fuzz, process

from common import active, read, sizes, standard
from data import context, features
from ranking.history import links, profile
from ranking.neighbors import tokens


def fit():
    x = features(0, context)
    raw = read(0, 'search_id pctr')
    y = standard(raw.pctr, sizes(raw.search_id)).clip(-4, 4)
    params = dict(num_threads=1, learning_rate=.10, num_leaves=18, min_data_in_leaf=250,
                  feature_fraction=.83, feature_fraction_seed=71, lambda_l2=5, max_bin=63,
                  force_col_wise=True, verbosity=-1, objective='regression')
    return lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=75)


def similarity(u, v):
    score = process.cdist(u, v, scorer=fuzz.ratio, workers=1) * .01
    score[np.asarray(u) == ''] = 0
    score[:, np.asarray(v) == ''] = 0
    return score**3


def signal(day, model):
    cols = 'search_id price query title user_logcat_hours_since_view'
    raw = read(day, ' '.join(profile) + ' ' + cols)
    n = sizes(raw.search_id)
    start = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    ctr = model.predict(features(day, context), num_threads=1).astype('f')
    titles = raw.title.fillna('').to_numpy()
    queries = raw['query'].fillna('').to_numpy()[start]
    price = np.log1p(raw.price.to_numpy())
    out = np.zeros(len(raw), dtype='f')

    def describe(k):
        rows = slice(start[k], start[k] + n[k])
        text = [tokens(t) for t in titles[rows]]
        query = set(tokens(queries[k]))
        extra = [' '.join(w for w in t if w not in query) for t in text]
        return rows, [' '.join(t) for t in text], extra

    for j, k, _, _ in links(raw, start, g):
        if n[k] <= 20:
            continue
        prev, prev_title, prev_extra = describe(j)
        i, now_title, now_extra = describe(k)
        text = similarity(now_title, prev_title)
        trim = similarity(now_extra, prev_extra)
        cost = np.exp(-3 * abs(price[i, None] - price[None, prev]))
        joint = (.4 * text + .6 * trim) * (.3 + .7 * cost)
        out[i] = (joint @ ctr[prev]) / (1 + joint.sum(axis=1))
    return out[active(day).index] if day < 5 else out

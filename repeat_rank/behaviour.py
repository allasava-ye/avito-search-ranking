import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from rapidfuzz import fuzz, process

from metric import evaluate, ideal, sizes


cache = Path('.cache/fifteenth/behaviour')


def match(a, b, scorer=fuzz.token_set_ratio):
    return process.cpdist(a.to_numpy(), b.to_numpy(), scorer=scorer, workers=1, dtype=np.uint8)


def features(day):
    path = cache / f'day_{day}.parquet'
    if path.exists():
        return pd.read_parquet(path)
    f = pd.read_parquet(f'.cache/day_{day}.parquet')
    n = sizes(f.search_id)
    g = np.repeat(np.arange(len(n)), n)
    for k in ['title', 'query']:
        f[k] = f[k].fillna('').str.lower().str.replace('ё', 'е')
    x = pd.DataFrame(index=f.index)
    if day < 5:
        keep = f.target.groupby(g).transform('max') > 0
        x = x[keep].reset_index(drop=True)
        f = f[keep].reset_index(drop=True)
        n = sizes(f.search_id)
        g = np.repeat(np.arange(len(n)), n)
        x['target'] = f.target.astype('int8')
    x['n'] = n[g]
    for k in f:
        if k.startswith('user_') or k in ['price_vs_user_logcat_median_7d', 'category']:
            x[k] = f[k].astype('float32')
    q, title = f['query'], f.title
    x['qlen'] = q.str.len()
    x['tlen'] = title.str.len()
    x['digits'] = title.str.count(r'\d')
    x['letters'] = title.str.count('[a-z]')
    x['words'] = title.str.count(' ')
    x['tokens'] = match(q, title)
    x['strict'] = match(q, title, fuzz.ratio)
    x['partial'] = match(q, title, fuzz.partial_ratio)
    x['dupes'] = title.groupby([g, title], sort=False).transform('size')
    p = f.pctr
    price = np.log1p(f.price.clip(lower=0))
    age = np.log1p(f.item_age_days.clip(lower=0))
    budget = f.price_vs_user_logcat_median_7d.abs()
    seen = f.user_item_views_7d > 0
    x['seen'] = seen.groupby(g).transform('sum')
    x['seen_gap'] = f.user_item_hours_since_view - f.user_logcat_hours_since_view
    x['logcat_gap'] = f.user_logcat_views_7d - f.user_logcat_views_7d.groupby(g).transform('max')
    x['price_hits'] = f.groupby([g, 'price'], sort=False).price.transform('size')
    x['age_day'] = f.item_age_days % 1
    x['price_tail'] = f.price % 100
    x['age_hrs'] = (f.item_age_days * 24).round() % 24
    high = p.groupby(g).rank(pct=True).gt(0.7)
    for name, a in [('price', price), ('p', p), ('age', age), ('budget', budget),
                    ('match', x.tokens), ('text', x.strict), ('len', x.tlen)]:
        b = a.astype(float).groupby(g)
        x[name] = a
        x[name + '_rank'] = b.rank(pct=True)
        x[name + '_delta'] = a - b.transform('mean')
        if name in ['price', 'p', 'age']:
            x[name + '_std'] = b.transform('std')
            x[name + '_z'] = x[name + '_delta'] / (0.001 + x[name + '_std'])
            x[name + '_max'] = b.transform('max') - a
            x[name + '_min'] = a - b.transform('min')
            x[name + '_seen'] = a - a.where(seen).groupby(g).transform('median')
            x[name + '_center'] = (a - b.transform('median')).abs()
            x[name + '_top'] = a - a.where(high).groupby(g).transform('median')
    for name in ['age', 'price']:
        z = x[name + '_z']
        x[name + '_corr'] = (z * x.p_z).groupby(g).transform('mean')
        x[name + '_resid'] = x.p_z - z * x[name + '_corr']
    x['position'] = p.groupby(g).rank(ascending=False)
    x = x.astype('float32')
    if day < 5:
        x.to_parquet(path, index=False)
    print(day, x.shape, flush=True)
    return x


def labels(x):
    y = x.pop('target').to_numpy()
    n = x.n.to_numpy(dtype='int32')
    starts = np.zeros(len(y), dtype=bool)
    i = 0
    while i < len(y):
        starts[i] = True
        i += n[i]
    return y, n[starts]


def train(day):
    x = pd.concat([features(d) for d in range(min(day - 1, 5))], ignore_index=True)
    y, n = labels(x)
    w = y / np.repeat(ideal(y, n), n)
    prob = np.where(y > 0, 1, 0.16)
    keep = np.random.default_rng(81).random(len(y)) < prob
    x, w, weights = x[keep], w[keep], 1 / prob[keep]
    model = CatBoostClassifier(iterations=120, learning_rate=.135, depth=6,
                               border_count=64, l2_leaf_reg=3, thread_count=2,
                               allow_writing_files=False, verbose=60,
                               loss_function='CrossEntropy', random_seed=81)
    model.fit(x, w, sample_weight=weights)
    del x
    gc.collect()
    scores = []
    for d in ([day] if day < 5 else range(8, 13)):
        x = features(d)
        if day < 5:
            labels(x)
        pred = model.predict(x, prediction_type='RawFormulaVal', thread_count=2)
        scores.append(pred)
    score = np.concatenate(scores).astype('float32')
    assert np.isfinite(score).all()
    np.save(cache / f'past_{day}.npy', score)


if __name__ == '__main__':
    cache.mkdir(parents=True, exist_ok=True)
    for day in map(int, sys.argv[1:] or [2, 3, 4, 8]):
        train(day)

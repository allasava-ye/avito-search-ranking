import os
import re
import sys
from collections import Counter
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd
import pyarrow as pa
from rapidfuzz import fuzz

import metric

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
path = Path('.cache/fifteenth/lex')
path.mkdir(exist_ok=True, parents=True)
word = re.compile('[a-z]+|[а-я]+|[0-9]+').findall
style = re.compile('нов[ыао]|оригин|срочн|идеал|отличн|новое')
fault = re.compile('запчаст|ремонт|разбор|неиспр|дефект|разбит|слом|трещин|замен|копи[яи]|муляж|аренд')


def words(s):
    return word(s.lower().replace('ё', 'е'))


def lexical(frame, n):
    query = frame['query'].fillna('').to_numpy()
    titles = frame.title.fillna('').to_numpy()
    output = np.empty((len(frame), 30), 'f')
    start = 0
    for m in n.tolist():
        q = words(query[start])
        qstr = ' '.join(q)
        plain = ''.join(q)
        qset = set(q)
        qpre = {s[:4] for s in q}
        nums = {s for s in q if s.isdigit()}
        tokens = [words(t) for t in titles[start:start + m]]
        freq = Counter(w for row in tokens for w in set(row))
        weights = {s: 1 / (1 + freq[s]) ** .5 for s in sorted(qset)}
        denom = sum(weights.values()) or 1
        exact = Counter(' '.join(t) for t in tokens)
        for t in tokens:
            raw = titles[start]
            main = ' '.join(t)
            rawplain = ''.join(t)
            common = qset.intersection(t)
            tnums = {s for s in t if s.isdigit()}
            nonquery = [freq[w] for w in t if w not in qset]
            pre = qpre.intersection(w[:4] for w in t)
            partial = [max((fuzz.ratio(w, v) for v in t), default=0) for w in q]
            output[start] = (
                len(q), len(plain), len(nums), len(raw), len(t), len(tnums),
                len(common) / max(len(qset), 1), len(common) / max(len(t), 1),
                len(pre) / max(len(qpre), 1), len(nums & tnums), len(tnums - nums),
                sum(weights[w] for w in sorted(common)) / denom,
                sum(nonquery) / max(1, len(nonquery)) / m, max(nonquery, default=0) / m,
                len(nonquery), nonquery.count(1), exact[main],
                int(bool(q and t) and q[0] == t[0]), plain in rawplain, plain == rawplain,
                fuzz.ratio(qstr, main), fuzz.partial_ratio(plain, rawplain),
                min(partial, default=0), sum(partial) / max(len(q), 1),
                int(bool(style.search(main))), int(bool(fault.search(main))),
                sum(c.isupper() for c in raw), len(raw) - len(rawplain),
                int(raw.isascii()), int('для' in t)
            )
            start += 1
    return output


def prepare(d):
    frame = pd.read_parquet(f'.cache/day_{d}.parquet')
    if d < 5:
        good = frame.groupby('search_id', sort=False).target.transform('max') > 0
        frame = frame.loc[good].reset_index(drop=True)
    n = metric.sizes(frame.search_id)
    assert len(n) == frame.search_id.nunique()
    y = frame.target.to_numpy('i') if d < 5 else np.zeros(len(frame), 'i')
    key = np.repeat(np.arange(len(n)), n)
    lex = lexical(frame, n)
    p = frame.pctr
    price = np.log1p(frame.price)
    age = np.log1p(frame.item_age_days.clip(lower=0))
    budget = frame.price_vs_user_logcat_median_7d
    known = frame.user_item_views_7d.fillna(0)
    dense = [p, price, age, budget.fillna(0), budget.abs().fillna(0), np.log1p(known),
             np.log1p(frame.user_item_hours_since_view.fillna(180)), np.log1p(n[key]),
             np.log1p(frame.user_views_7d.fillna(0)), np.log1p(frame.user_logcat_views_7d.fillna(0)),
             frame.user_logcat_view_share_7d.fillna(0),
             np.log1p(frame.user_logcat_hours_since_view.fillna(180)),
             np.log1p(frame.user_logcat_median_view_price_7d.fillna(0)), budget.isna(),
             frame.price % 100 == 0, frame.price % 10 == 0, frame.price % 10 == 9,
             np.log1p(frame.price % 1000), frame.price <= 1, frame.item_age_days % 1,
             frame.item_age_days < 1, p == 0, np.log(.01 + p)]
    columns = [np.column_stack(dense).astype('f'), lex]
    for a in [p, price, age, budget.abs().fillna(0), pd.Series(lex[:, 11]),
              pd.Series(lex[:, 23]), pd.Series(lex[:, 3]), pd.Series(lex[:, 12])]:
        group = a.groupby(key, sort=False)
        sd = group.transform('std').fillna(0)
        med = group.transform('median')
        columns.append(np.column_stack([a - med, (a - group.transform('mean')) / (sd + .0001),
                       group.rank(pct=True), med, sd, a - group.transform('max')]).astype('f'))
    for b in [frame.title.fillna(''), frame.price]:
        g = p.groupby([key, b], sort=False)
        columns.append(np.column_stack([g.transform('size'), p - g.transform('max')]).astype('f'))
    x = np.concatenate(columns, axis=1)
    assert np.isfinite(x).all()
    np.savez(path / f'features_{d}.npz', x=x, n=n, y=y, c=frame.category.to_numpy('i'))
    print(d, x.shape, len(n), flush=True)


def load(days):
    source = [np.load(path / f'features_{d}.npz') for d in days]
    n, y, c = (np.concatenate([a[k] for a in source]) for k in ('n', 'y', 'c'))
    x = np.empty((len(c), 106), 'f')
    first = 0
    for a in source:
        b = a['x']
        x[first:first + len(b), :-1] = b
        first += len(b)
        a.close()
    x[:, -1] = c
    return x, n, y


def signal(labels, n):
    return (labels / np.repeat(metric.ideal(labels, n), n)).astype('f')


def train(d, rank):
    import lightgbm as lgb

    x, n, y = load(range(d - 1 if d < 5 else 5))
    params = dict(num_leaves=15, min_data_in_leaf=280, learning_rate=.055, max_bin=85,
                  num_threads=2, seed=76, feature_fraction=.81, bagging_fraction=.9,
                  bagging_freq=1, verbosity=-1, lambda_l2=7., force_col_wise=True)
    if rank:
        labels = y
        params.update(objective='lambdarank', label_gain=[0, 1, 2, 3], lambdarank_truncation_level=11)
    else:
        labels = signal(y, n)
        params.update(objective='cross_entropy')
    data = lgb.Dataset(x, labels, group=n if rank else None, categorical_feature=[x.shape[1] - 1])
    it = 170 if rank else 135
    prefix = 'rank' if rank else 'gb'
    model = lgb.train(params, data, num_boost_round=it)
    del data, x
    scores = []
    for day in ([d] if d < 5 else range(8, 13)):
        xx, _, _ = load([day])
        pred = model.predict(xx, raw_score=True, num_threads=2).astype('f')
        scores.append(pred)
        del xx
    np.save(path / f'{prefix}_{it}_{d}.npy', np.concatenate(scores))
    print(d, prefix, 'done', flush=True)


def combine(d):
    a = np.load(path / f'gb_135_{d}.npy')
    b = np.load(path / f'rank_170_{d}.npy')
    scores = .4 * a + .6 * b
    assert scores.shape == a.shape == b.shape and np.isfinite(scores).all()
    if d == 8:
        assert len(scores) == 979632
    np.save(path / f'score_{d}.npy', scores)
    if d < 5:
        ds = np.load(path / f'features_{d}.npz')
        for label, pred in [('gb', a), ('rank', b), ('joint', scores)]:
            v = metric.evaluate(ds['y'], ds['n'], pred)
            print(d, label, len(v), round(v.mean(), 8), flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'run'
    days = list(map(int, sys.argv[2:]))
    if mode not in ('prep', 'fit', 'run'):
        raise SystemExit('prep | fit | run')
    if mode in ('prep', 'run'):
        for d in (days if mode == 'prep' and days else [*range(5), *range(8, 13)]):
            prepare(d)
    if mode in ('fit', 'run'):
        for d in days or [2, 3, 4, 8]:
            train(d, False)
            train(d, True)
            combine(d)
    if mode == 'run':
        for d in [*range(5), *range(8, 13)]:
            (path / f'features_{d}.npz').unlink()

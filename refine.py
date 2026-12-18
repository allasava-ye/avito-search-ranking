import argparse
import gc
import time

import numpy as np
import pandas as pd

from choice import models
from compare import mix, normal, rows
from metric import ideal, evaluate, sizes
from prepare import cache
from train import load_day, splits

work = cache / 'v2'


def sample(days, end, block):
    kind, *extras = block.split('+')
    tables, labels, lengths = [], [], []
    for day in days:
        x, df = load_day(day, end, kind + '+idf+semantic+local')
        n = sizes(df.search_id)
        use = slice(None)
        if day < 5:
            raw = pd.read_parquet(cache / f'day_{day}.parquet', columns=['search_id', 'target'])
            use = raw.groupby('search_id', sort=False).target.transform('max') > 0
            assert raw.loc[use, 'search_id'].reset_index(drop=True).equals(df.search_id)
        more = []
        for extra in extras:
            key = 'exposure' if extra == 'sparse' and day < 4 else extra
            path = work / key / f'{day}.parquet'
            part = pd.read_parquet(path).loc[use].reset_index(drop=True)
            if extra == 'cross':
                p = part.cross
                group = np.repeat(np.arange(len(n)), n)
                g = p.groupby(group)
                part['cross_rank'] = g.rank(pct=True)
                part['cross_gap'] = p - g.transform('max')
                part['cross_rel'] = p - g.transform('mean')
                part['cross_z'] = part.cross_rel / g.transform('std').clip(lower=.01)
            more.append(part)
        tables.append(pd.concat([x.reset_index(drop=True), *more], axis=1))
        labels.append(df)
        lengths.append(n)
    return pd.concat(tables, ignore_index=True), pd.concat(labels, ignore_index=True), np.concatenate(lengths)


def list_loss(n, target):
    starts = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    total = np.add.reduceat(target, starts)[group]

    def loss(raw, data):
        exp = np.exp(raw.clip(-25, 25))
        p = exp / np.add.reduceat(exp, starts)[group]
        return p * total - target, (p * (1 - p) * total).clip(min=1e-6)

    return loss


def boost(x, y, n, v, method, seed, steps):
    import lightgbm as lgb

    norm = y / np.repeat(ideal(y, n), n)
    target = norm
    objective = 'cross_entropy'
    leaves, leaf, reg, fraction, rate = 31, 220, 6, .9, .07
    if method in ['list', 'listunit', 'listsmall', 'listdeep']:
        if method == 'listunit':
            target = y / np.repeat(np.add.reduceat(y, n.cumsum() - n), n)
        objective = list_loss(n, target)
    if method in ['small', 'listsmall']:
        leaves, leaf, reg, fraction = 15, 350, 8, .72
    if method in ['deep', 'listdeep']:
        leaves, leaf, reg, fraction, rate = 63, 180, 8, .65, .05
    if method in ['event', 'contact']:
        objective = 'binary'
        target = (y == 3 if method == 'contact' else y > 0).astype(float)
    if method in ['rank_xendcg', 'lambdarank']:
        objective = method
        target = np.minimum(y, 2)
    if method == 'multi':
        objective, target = 'multiclass', np.minimum(y, 2)
    params = dict(objective=objective, num_leaves=leaves, min_data_in_leaf=leaf,
                  learning_rate=rate, feature_fraction=fraction, lambda_l2=reg, seed=seed,
                  max_bin=127, verbosity=-1, deterministic=True, force_col_wise=True, num_threads=4,
                  label_gain=[0, 1, 3], metric='None', lambdarank_truncation_level=11)
    if method == 'multi':
        params['num_class'] = 3
    dataset = lgb.Dataset(x, label=target, group=n, categorical_feature=['category'])
    model = lgb.train(params, dataset, num_boost_round=max(steps))
    for step in steps:
        p = model.predict(v, num_iteration=step, num_threads=4)
        yield p[:, 1] + 3 * p[:, 2] if method == 'multi' else p


def check(end, day, block, methods, seed, steps, refresh=False):
    out = work / 'pred' / f'{end}_{day}'
    out.mkdir(parents=True, exist_ok=True)
    x, train, n = sample(range(end+1), end, block)
    v, valid, m = sample([day] if day < 5 else range(8, 13), end, block)
    expected, _ = rows(end, day)
    assert expected.equals(valid) and x.columns.equals(v.columns)
    print(end, day, block, x.shape, v.shape, flush=True)
    base = mix(end, day, models) / 3
    for method in methods:
        before = time.monotonic()
        name = f'{block}_{method}_{seed}'
        filename = out / (name + '.npz')
        scores = {}
        if filename.exists():
            with np.load(filename) as saved:
                scores.update(saved)
        if not refresh and all(str(s) in scores for s in steps):
            continue
        preds = boost(x, train.target.to_numpy(), n, v, method, seed, steps)
        for step, p in zip(steps, preds, strict=True):
            assert np.isfinite(p).all()
            scores[str(step)] = p.astype('f')
            if day < 5:
                y = valid.target.to_numpy()
                alone = evaluate(y, m, scores[str(step)]).mean()
                combo = evaluate(y, m, base + normal(scores[str(step)], m)).mean()
                print(day, name, step, round(alone, 7), round(combo, 7), flush=True)
        np.savez(filename, **scores)
        print(name, round(time.monotonic() - before, 2), flush=True)
        gc.collect()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=splits)
    parser.add_argument('block')
    parser.add_argument('methods', nargs='+')
    parser.add_argument('--seed', type=int, default=71)
    parser.add_argument('--steps', nargs='+', type=int, default=[45, 70, 100])
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    for end, day in splits[args.stage]:
        check(end, day, args.block, args.methods, args.seed, args.steps, args.refresh)

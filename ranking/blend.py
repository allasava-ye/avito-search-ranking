from pathlib import Path

import numpy as np
import pandas as pd

import blend_v2
from compare import bootstrap, normal, rows
from metric import evaluate
from prepare import cache, keys
from ranking import check_days, folder, models, test_days
from ranking.history import rel
from ranking.innovation import bonus


def signals(day):
    columns = keys + (['target'] if day < 5 else [])
    frame = pd.read_parquet(cache / f'day_{day}.parquet', columns=columns)
    fields = {
        'history': ['history_delta'],
        'affinity': ['aff_band'],
        'variants': ['var_dominated', 'var_pack'],
        'innovation': ['inn_prior', 'inn_delta']
    }
    for name, names in fields.items():
        frame[names] = pd.read_parquet(folder / name / f'{day}.parquet', columns=names)
    if day < 5:
        frame = frame.loc[frame.groupby('search_id', sort=False).target.transform('max') > 0]
    return frame


def predict(day):
    frame, n = rows(day - 2 if day < 5 else 4, day)
    days = [day] if day < 5 else test_days
    x = pd.concat([signals(d) for d in days], ignore_index=True)
    assert x[keys].equals(frame[keys])
    base = np.load(folder / f'calibrated/{day}.npy') + x.history_delta.to_numpy()
    variants = -.15 * x.var_dominated.gt(0).to_numpy() - .15 * x.var_pack.gt(0).to_numpy()
    adjustment = bonus(x) + .1 * rel(x.aff_band, n) + variants
    with np.load(folder / f'networks/{day}.npz') as scores:
        nets = [normal(scores[f'{kind}{seed}'].astype(float), n) for kind, seed in models]
    pred = .8 * (base + adjustment) + .2 * np.mean(nets, axis=0)
    assert len(pred) == n.sum() and np.isfinite(pred).all()
    return pred


def compare():
    results = []
    parts = []

    def record(day, before, after, query):
        delta = after - before
        results.append([day, len(delta), before.mean(), after.mean(), delta.mean(),
                        (delta > 0).sum(), (delta < 0).sum(), *bootstrap(delta, query)])

    for day in check_days:
        frame, n, _, old = blend_v2.predict(day - 2, day)
        y = frame.target.to_numpy()
        query = frame['query'].iloc[n.cumsum() - n].fillna('').str.lower().str.replace('ё', 'е')
        query = query.str.split().str.join(' ').to_numpy()
        part = evaluate(y, n, old), evaluate(y, n, predict(day)), query
        record(day, *part)
        parts.append(part)
    record('all', *(np.concatenate(v) for v in zip(*parts)))
    columns = 'day searches v2 v3 delta wins losses query_low query_high'.split()
    table = pd.DataFrame(results, columns=columns)
    Path('results').mkdir(exist_ok=True)
    table.to_csv('results/v3.csv', index=False, float_format='%.9f')
    print(table.to_string(index=False))
    rows.cache_clear()

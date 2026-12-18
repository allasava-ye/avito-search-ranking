from pathlib import Path

import numpy as np
import pandas as pd

from choice import models
from compare import bootstrap, mix, normal, read, rows
from metric import evaluate
from prepare import cache, keys

folder = cache / 'v2'
seeds = (42, 11)
epochs = (4, 6, 8)
steps = (65, 95)
fallback = (32, 97, 101)


def records(day, kind):
    fields = keys + ['query', 'category', 'user_history_present', 'user_item_views_7d']
    if day < 5:
        fields.append('target')
    data = pd.read_parquet(cache / f'day_{day}.parquet', columns=fields)
    ahead = pd.read_parquet(folder / kind / f'{day}.parquet', columns=['exp_local_count', 'exp_local_overlap'])
    frame = pd.concat([data, ahead], axis=1)
    if day < 5:
        frame = frame.loc[frame.groupby('search_id', sort=False).target.transform('max') > 0]
    return frame


def inputs(end, day, kind='exposure'):
    df, n = rows(end, day)
    days = [day] if day < 5 else range(8, 13)
    frame = pd.concat([records(d, kind) for d in days], ignore_index=True)
    assert frame[keys].equals(df[keys])
    base = mix(end, day, models) / 3
    repeat = (frame.exp_local_count.values > 0) * (1.12 - .75 * frame.exp_local_overlap.values)
    return frame, n, base, repeat


def network(end, day, n, kind='exposure', runs=seeds, times=epochs):
    with np.load(folder / f'net/{end}_{day}.npz') as f:
        names = [f'list_group_text_{kind}_{seed}_{k}' for seed in runs for k in times]
        return normal(np.mean([f[key] for key in names], axis=0), n)


def trees(end, day, n, kind='exposure', name='ce', seed=71, times=steps):
    path = folder / f'pred/{end}_{day}/slim+text+group+{kind}_{name}_{seed}.npz'
    with np.load(path) as f:
        return normal(np.mean([f[str(k)] for k in times], axis=0), n)


def predict(end, day, kind='exposure', keep=fallback):
    frame, n, base, repeat = inputs(end, day, kind)
    raw = [read(end, day, name, step) for name, step, weight in models]
    logits = (np.log(raw[0] + 1e-5) + np.log(raw[1] + 1e-5) + raw[2]) / 3
    net = network(end, day, n, kind + '_cross')
    tree = trees(end, day, n, kind)
    pred = (2 * net + tree + normal(logits, n) - repeat) / 4
    plain = frame.category.isin(keep).to_numpy()
    pred[plain] = base[plain]
    assert np.isfinite(pred).all()
    return frame, n, base, pred


def evaluate_days(out=None):
    rows_out, details, deltas, blocks = [], [], [], []
    for day, kind in [(2, 'exposure'), (3, 'exposure'), (4, 'exposure'), (4, 'sparse')]:
        frame, n, base, pred = predict(day-2, day, kind, keep=())
        y = frame.target.to_numpy()
        v1 = evaluate(y, n, base)
        blended = evaluate(y, n, pred)
        pred = np.where(frame.category.isin(fallback), base, pred)
        v2 = evaluate(y, n, pred)
        delta = v2 - v1
        starts = n.cumsum()-n
        group = frame.iloc[starts]
        query = group['query'].fillna('').str.lower().str.replace('ё','е').str.split().str.join(' ').to_numpy()
        if kind == 'exposure':
            deltas.append(delta)
            blocks.append(query)
        metrics = [day, kind, len(n), v1.mean(), blended.mean(), v2.mean(), delta.mean(),
                   *bootstrap(delta), *bootstrap(delta, query)]
        rows_out.append(metrics)
        print(day, kind, np.round(metrics[3:], 7), flush=True)
        for tag, labels in {
            'contact': np.maximum.reduceat(y, starts) == 3,
            'history': group.user_history_present.fillna(0).to_numpy() > 0,
            'seen': np.maximum.reduceat(frame.user_item_views_7d.fillna(0).to_numpy(), starts) > 0,
            'repeat': np.maximum.reduceat(frame.exp_local_count.values, starts) > 0,
            'category': group.category.to_numpy()
        }.items():
            for value in np.unique(labels):
                idx = labels == value
                details.append([day, kind, tag, value, idx.sum(), v1[idx].mean(), blended[idx].mean(), v2[idx].mean(), delta[idx].mean()])
    parts = pd.DataFrame(details, columns='day mode segment value searches v1 blended v2 delta'.split())
    categories = parts.loc[(parts.segment == 'category') & (parts.day < 4)]
    dev = categories.loc[(categories.searches >= 100) & (categories.blended < categories.v1)]
    freq = dev.groupby('value').size()
    print('первая версия лучше в оба дня', freq.index[freq == 2].tolist())
    diff = np.concatenate(deltas)
    print('все дни', len(diff), diff.mean(), bootstrap(diff), bootstrap(diff, np.concatenate(blocks)))
    if out:
        path = Path(out)
        path.mkdir(exist_ok=True, parents=True)
        columns = 'day mode searches v1 blended v2 delta low high query_low query_high'.split()
        pd.DataFrame(rows_out, columns=columns).to_csv(path / 'v2.csv', index=False, float_format='%.8f')
        parts.to_csv(path / 'v2_groups.csv', index=False, float_format='%.8f')


if __name__ == '__main__':
    evaluate_days('results')

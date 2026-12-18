from functools import lru_cache

import numpy as np
import pandas as pd

from metric import evaluate, sizes
from prepare import cache


@lru_cache(maxsize=3)
def rows(end, day):
    df = pd.read_parquet(cache / f'{end}_{day}/rows.parquet')
    return df, sizes(df.search_id)


def score(end, day, values):
    df, n = rows(end, day)
    return evaluate(df.target.to_numpy(), n, values)


def read(end, day, tag, step):
    if tag.startswith('joint_'):
        name = tag.removeprefix('joint_')
        base = read(end, day, 'event-' + tag.split('-', 1)[1], step)
        extra = read(end, day, name, step)
        return base + 2 * extra * (base if name.startswith('conditional') else 1)
    with np.load(cache / f'{end}_{day}/{tag}.npz') as data:
        return data[str(step)]


def compare(end, day):
    folder = cache / f'{end}_{day}'
    result = []
    times = pd.read_csv(folder / 'times.csv', names=['model', 'seconds', 'mb'])
    for path in sorted(folder.glob('*.npz')):
        tag = path.stem
        with np.load(path) as data:
            for step in data:
                values = data[step]
                result.append((tag, int(step), score(end, day, values).mean()))
                if tag.startswith('event-'):
                    for name in ['contact', 'conditional']:
                        key = tag.replace('event-', name + '-')
                        if not (folder / f'{key}.npz').exists():
                            continue
                        with np.load(folder / f'{key}.npz') as component:
                            if step not in component:
                                continue
                            other = component[step]
                        if name == 'conditional':
                            other *= values
                        joint = score(end, day, values + 2 * other).mean()
                        result.append(('joint_' + key, int(step), joint))
    data = pd.DataFrame(result, columns=['model', 'step', 'ndcg'])
    data['train_end'] = end
    data['day'] = day
    data['groups'] = len(rows(end, day)[1])
    d = pd.read_parquet(cache / f'day_{day}.parquet', columns=['search_id', 'pctr', 'target'])
    g = sizes(d.search_id)
    baseline = np.nanmean(evaluate(d.target.to_numpy(), g, d.pctr.to_numpy()))
    data['pctr'] = baseline
    data['delta'] = data.ndcg - baseline
    return data.merge(times.drop_duplicates('model', keep='last'), how='left')


def summary():
    results = [compare(i, d) for i, d in [(0, 2), (1, 3), (2, 4), (0, 4), (3, 4)]
               if (cache / f'{i}_{d}/times.csv').exists()]
    all_runs = pd.concat(results, ignore_index=True)
    all_runs.to_csv(cache / 'scores.csv', index=False)
    dev = all_runs[all_runs.day < 4]
    by_day = dev.pivot(index=['model', 'step'], columns='day', values='ndcg')
    if 3 in by_day:
        by_day['avg'] = (by_day[2] * 5958 + by_day[3] * 5938) / 11896
        print(by_day.dropna().sort_values('avg', ascending=False).reset_index()
              .drop_duplicates('model').to_string(index=False))
    else:
        print(by_day)


def normal(values, n, ranks=False):
    data = pd.Series(values)
    g = data.groupby(np.repeat(np.arange(len(n)), n), sort=False)
    if ranks:
        return g.rank(method='average').to_numpy()
    return ((data - g.transform('mean')) / g.transform('std').clip(lower=1e-8)).fillna(0).to_numpy()


def mix(end, day, plan, ranks=False):
    _, n = rows(end, day)
    if len(plan) == 1:
        return read(end, day, *plan[0][:2])
    return sum(weight * normal(read(end, day, tag, step), n, ranks) for tag, step, weight in plan)


def bootstrap(delta, labels=None):
    if labels is None:
        labels = np.arange(len(delta))
    _, keys = np.unique(labels, return_inverse=True)
    weights = np.bincount(keys)
    changes = np.bincount(keys, weights=delta)
    rng = np.random.default_rng(42)
    values = []
    for _ in range(20):
        idx = rng.integers(len(weights), size=(100, len(weights)))
        values.extend(changes[idx].sum(1) / weights[idx].sum(1))
    return np.quantile(values, [.025, .975])


if __name__ == '__main__':
    summary()

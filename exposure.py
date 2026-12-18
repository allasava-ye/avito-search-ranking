import argparse

import numpy as np
import pandas as pd
import pyarrow as pa

from metric import sizes
from prepare import cache

folder = cache / 'v2/exposure'


def previous(keys, age, prob, rank, query):
    order = np.lexsort((age, *keys))
    same = np.ones(len(age), dtype=bool)
    same[0] = False
    for a in keys:
        same[1:] &= a[order[1:]] == a[order[:-1]]
    positions = np.arange(len(age), dtype='int32')
    first = np.maximum.accumulate(np.where(same, 0, positions))
    current = age[order]
    earlier = np.r_[False, current[1:] > current[:-1]]
    boundary = np.maximum.accumulate(np.where(same & ~earlier, 0, positions))
    count = boundary - first
    last = order[(boundary - 1).clip(min=0)]
    index = np.empty_like(positions)
    index[order] = positions
    last = last[index]
    count = count[index]
    def delta(x):
        return np.where(count > 0, x - x[last], np.nan)
    return {
        'count': count, 'minutes': 1440 * delta(age), 'p_diff': delta(prob),
        'rank_diff': delta(rank), 'same_query': (count > 0) & (query == query[last])
    }


def build(df):
    lengths = sizes(df.search_id)
    group = np.repeat(np.arange(len(lengths)), lengths)
    def code(name):
        return pd.factorize(df[name])[0].astype('i4')
    item, query = code('item_id'), code('query')
    loc = df.location_id.to_numpy()
    activity = df.user_views_7d.fillna(0).to_numpy()
    p = df.pctr.to_numpy()
    age = df.item_age_days.to_numpy()
    rank = df.pctr.groupby(group).rank(pct=True).to_numpy()
    def past(*keys):
        return previous(keys, age, p, rank, query)
    stats = past(item)
    profile = past(item, loc, activity, code('user_logcat_views_7d'), code('user_logcat_median_view_price_7d'))
    same = past(item, loc, query)
    out = {'item_' + k: v for k, v in stats.items()}
    for k, v in profile.items():
        out['profile_' + k] = np.where(activity > 0, v, np.nan)
    out['local_count'] = same['count']
    out['local_p'] = same['p_diff']
    out['local_minutes'] = same['minutes']
    for prefix in ['item', 'profile', 'local']:
        count = pd.Series(out[prefix + '_count'])
        rate = count.gt(0).groupby(group).transform('mean')
        out[prefix + '_overlap'] = rate
        out[prefix + '_fresh'] = (1 - count.gt(0).astype(float)) * rate
        out[prefix + '_share'] = count / (1 + count.groupby(group).transform('mean'))
    return pd.DataFrame(out, dtype='float32').add_prefix('exp_')


def thin(df):
    lengths = sizes(df.search_id)
    rng = np.random.default_rng(42)
    part = np.repeat(rng.integers(2, size=len(lengths)), lengths)
    groups = []
    for k in range(2):
        batch = df.loc[part == k]
        x = build(batch)
        x.index = batch.index
        groups.append(x)
    return pd.concat(groups).sort_index()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--thin', action='store_true')
    reduced = parser.parse_args().thin
    if reduced:
        folder = folder.with_name('sparse')
    folder.mkdir(exist_ok=True, parents=True)
    pa.set_cpu_count(1)
    cols = ('search_id item_id query location_id user_views_7d user_logcat_views_7d '
            'user_logcat_median_view_price_7d pctr item_age_days').split()
    for day in ([4] if reduced else [0, 2, 1, 3, 4, *range(8, 13)]):
        df = pd.read_parquet(cache / f'day_{day}.parquet', columns=cols)
        x = thin(df) if reduced else build(df)
        assert not np.isinf(x.to_numpy()).any()
        x.to_parquet(folder / f'{day}.parquet', compression='zstd', index=False)
        print(day, (x.filter(like='_count') > 0).mean().round(4).to_list(), flush=True)
        del x, df

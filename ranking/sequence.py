from time import monotonic

import numpy as np
import pandas as pd
import pyarrow as pa

from metric import sizes
from prepare import cache
from ranking import days


folder = cache / 'ranking/sequence'


def overlap(frame, group, n):
    item = pd.factorize(frame.item_id)[0]
    age = frame.item_age_days
    rows = pd.DataFrame({'item': item, 'age': age, 'group': group})
    ordered = rows.sort_values(['item', 'age'], kind='stable')
    by_item = ordered.groupby('item', sort=False)
    previous = by_item['group'].shift().where(by_item.age.diff() > 0)
    previous = previous.groupby([ordered.item, ordered.age], sort=False).transform('first')
    previous = previous.reindex(frame.index)
    count = frame.pctr.groupby([group, previous], sort=False).transform('size').fillna(0)
    return count / n[group]


def build(day):
    fields = ['search_id', 'item_id', 'item_age_days', 'pctr']
    frame = pd.read_parquet(cache / f'day_{day}.parquet', columns=fields)
    n = sizes(frame.search_id)
    group = np.repeat(np.arange(len(n)), n)
    p = frame.pctr
    by_search = p.groupby(group)
    logit = np.log(p.clip(lower=.0001) / (1 - p).clip(lower=.0001))
    return pd.DataFrame({
        'seq_n_better': by_search.rank(ascending=False, method='min') - 1,
        'seq_logit': logit - logit.groupby(group).transform('mean'),
        'seq_p_to_med': (p - by_search.transform('median')) / by_search.transform('std').clip(lower=.001),
        'seq_all_cohort': overlap(frame, group, n)
    }, dtype='float32')


if __name__ == '__main__':
    folder.mkdir(exist_ok=True, parents=True)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    for day in days:
        start = monotonic()
        result = build(day)
        assert not np.isinf(result.to_numpy()).any()
        result.to_parquet(folder / f'{day}.parquet', compression='zstd', index=False)
        print(day, result.shape, round(monotonic() - start, 1), flush=True)

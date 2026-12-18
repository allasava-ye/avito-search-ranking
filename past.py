import numpy as np
import pandas as pd

from idf import folds
from prepare import cache


def collect(data, col, with_target):
    ids, values = pd.factorize(pd.concat([d[col] if col == 'location_id' else d[col].fillna('') for d in data.values()]))
    parts = np.split(ids, np.cumsum([len(d) for d in data.values()])[:-1])
    indices = dict(zip(data, parts))
    views = np.zeros(len(values), dtype='int32')
    hits = np.zeros_like(views)
    last = -1
    packed = {}
    lag = 2 if with_target else 1
    for end, days in enumerate(folds):
        for day in days:
            stop = max(-1, min(end, day - lag))
            key = day, stop
            if key not in packed:
                if stop < last:
                    views.fill(0)
                    hits.fill(0)
                    last = -1
                for d in range(last + 1, stop + 1):
                    np.add.at(views, indices[d], 1)
                    if with_target:
                        np.add.at(hits, indices[d], data[d].target.to_numpy() > 0)
                last = stop
                n = views[indices[day]]
                if with_target:
                    count = hits[indices[day]]
                    packed[key] = (count + .4) / (20 + n)
                else:
                    packed[key] = np.log1p(n)
            yield (end, day), packed[key].astype('float32')


def build():
    data = {}
    for day in folds[-1]:
        fields = ['item_id', 'title', 'location_id', 'query']
        if day < 5:
            fields.append('target')
        data[day] = pd.read_parquet(cache / f'day_{day}.parquet', columns=fields)
    for mode in ['counts', 'past']:
        result = {}
        fields = ['item_id', 'title'] if mode == 'past' else ['item_id', 'title', 'query', 'location_id']
        for field in fields:
            for key, values in collect(data, field, mode == 'past'):
                if mode == 'past' and key[0] < 2:
                    continue
                result.setdefault(key, {})[mode + '_' + field] = values
        for (end, day), cols in result.items():
            pd.DataFrame(cols).to_parquet(cache / f'{mode}_{end}_{day}.parquet', index=False)
        print(mode, len(result))


if __name__ == '__main__':
    build()

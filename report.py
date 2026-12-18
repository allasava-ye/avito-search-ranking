from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from compare import bootstrap, mix, rows, score, summary
from metric import ideal, sizes
from prepare import cache, keys


out = Path('results')


def details(end, day, plan, ranks=False):
    df, n = rows(end, day)
    fields = ['search_id', 'item_id', 'query', 'category', 'user_history_present', 'pctr', 'target']
    data = pd.read_parquet(cache / f'day_{day}.parquet', columns=fields)
    lengths = sizes(data.search_id)
    active = np.repeat(ideal(data.target.to_numpy(), lengths) > 0, lengths)
    data = data.loc[active].reset_index(drop=True)
    assert data[keys].equals(df[keys])
    group = np.repeat(np.arange(len(n)), n)
    start = n.cumsum() - n
    predicted = mix(end, day, plan, ranks)
    pctr = data.pctr.to_numpy()
    base = score(end, day, pctr)
    model = score(end, day, predicted)
    delta = model - base
    query = data['query'].iloc[start].fillna('').str.lower().str.replace('ё', 'е')
    query = query.str.replace(r'\s+', ' ', regex=True).str.strip()
    lower, upper = bootstrap(delta)
    left, right = bootstrap(delta, query.to_numpy())
    print(end, day, len(n), 'pctr', base.mean(), 'модель', model.mean(), 'прирост', delta.mean())
    print('интервал по выдачам', lower, upper, 'по запросам', left, right)

    prior = pd.concat([pd.read_parquet(cache / f'day_{d}.parquet', columns=['query', 'item_id'])
                       for d in range(end + 1)], ignore_index=True)
    def seen(values, past):
        pool = pc.unique(pa.array(past))
        return pc.is_in(pa.array(values), value_set=pool, skip_nulls=True).to_numpy(zero_copy_only=False)

    is_known = seen(data.item_id, prior.item_id)
    new_query = ~seen(data['query'].iloc[start], prior['query'])
    del prior
    y = df.target.to_numpy()
    positives = np.add.reduceat((y > 0).astype(int), start)
    n3 = np.add.reduceat((y == 3).astype(int), start)
    cuts = {
        'все': np.ones(len(n), bool),
        'размер': np.where(np.isin(n, [30, 35, 50]), n.astype(str), 'другой'),
        'есть история': data.user_history_present.iloc[start].fillna(0).to_numpy(),
        'есть числа': query.str.contains('[0-9]').to_numpy(),
        'новый запрос': new_query,
        'все объявления новые': ~np.logical_or.reduceat(is_known, start),
        'есть контакт': n3 > 0,
        'есть единицы и тройки': (n3 > 0) & (positives > n3),
        'один положительный': positives == 1,
        'категория': data.category.to_numpy()[start]
    }
    segments = []
    for key, values in cuts.items():
        for value in np.unique(values):
            take = values == value
            label = str(value).lower() if key != 'все' else 'все'
            segments.append([key, label, take.sum(), base[take].mean(), model[take].mean(), delta[take].mean()])
    pd.DataFrame(segments, columns=['срез', 'значение', 'выдачи', 'pctr', 'модель', 'прирост']).to_csv(
        out / f'slices_{day}.csv', index=False, float_format='%.8f')
    def rank(v):
        return pd.Series(v).groupby(group).rank(method='first', ascending=False).to_numpy()

    a, b = rank(pctr), rank(predicted)
    changed = np.logical_or.reduceat((a != b) & ((a <= 10) | (b <= 10)), start)
    replaced = np.add.reduceat(((a > 10) & (b <= 10)).astype(int), start)
    print('изменён порядок', changed.mean(), 'замен на выдачу', replaced.mean(),
          'выигрыш', (delta > 1e-10).mean(), 'проигрыш', (delta < -1e-10).mean())
    for i in [delta.argmax(), delta.argmin()]:
        idx = np.arange(start[i], start[i] + n[i])
        pos = idx[y[idx] > 0]
        print('пример', i, 'размер', n[i], 'метки', y[pos], 'места', a[pos], b[pos])
    return [day, len(n), base.mean(), model.mean(), delta.mean(), lower, upper, left, right]


def write(plan, ranks=False):
    out.mkdir(exist_ok=True)
    summary()
    data = pd.read_csv(cache / 'scores.csv')
    blends = pd.read_csv(cache / 'blends.csv')
    blends['rank'] = blends['rank'].astype(str).str.lower()
    blends.to_csv(out / 'blends.csv', index=False, float_format='%.8f')
    data.to_csv(out / 'experiments.csv', index=False, float_format='%.8f')
    report = [details(d - 2, d, plan, ranks) for d in [2, 3, 4]]
    columns = ['день', 'выдачи', 'pctr', 'модель', 'прирост', 'нижняя', 'верхняя',
               'нижняя по запросам', 'верхняя по запросам']
    pd.DataFrame(report, columns=columns).to_csv(out / 'metrics.csv', index=False, float_format='%.8f')

from time import monotonic

import numpy as np
import pandas as pd
import pyarrow as pa

from metric import sizes
from prepare import cache
from ranking import days


folder = cache / 'ranking/affinity'
fields = ('search_id price item_age_days pctr user_logcat_median_view_price_7d '
          'user_item_views_7d user_item_hours_since_view user_logcat_views_7d '
          'user_logcat_hours_since_view user_views_7d').split()


def build(frame):
    n = sizes(frame.search_id)
    start = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    price, age, prob, median, views, item, count, last, total = (
        frame[k].fillna(0).to_numpy() for k in fields[1:])
    cost = np.log1p(price)
    seen = views > 0
    valid = (price > 0) & (median > 0)
    history = count > 0
    out = {}

    def add(x):
        return np.add.reduceat(x, start)[g]

    def low(x):
        return np.minimum.reduceat(x, start)[g]

    def high(x):
        return np.maximum.reduceat(x, start)[g]

    def save(name, value):
        out['aff_' + name] = value.astype('float32')

    latest = low(np.where(seen, item, np.inf))
    matched = (item == latest) & seen
    observed = add(seen)
    present = observed > 0
    since = np.where(history, last, 192.)
    save('delay', since - low(since))
    save('focus', np.log1p(count) - np.log1p(high(count)))
    save('end', np.where(seen, 1 / (1 + (item - last).clip(min=0) * 6), 0))
    save('recent', matched)
    save('repeat', views >= 2)
    save('daily', seen / (1 + np.abs(item - 24 * np.rint(item / 24))))
    weight = views / (1 + item / 24)
    save('weight', weight / add(weight).clip(min=1.e-6))
    hours = age * 24 - 3
    save('after_view', present & (hours < latest))
    save('after_visit', present & history & (hours < last))
    save('fresh', (hours < last) * history * count / total.clip(min=1))
    save('typical', valid & (np.abs(cost - np.log1p(median)) < .3) & (count > 50))
    save('budget_gap', valid * np.abs(cost - np.log1p(median)) * np.log1p(count))
    ranks = pd.Series(cost).groupby(g, sort=False).rank().to_numpy()
    pct = (ranks - .5) / n[g] - .5
    center = add(cost * seen) / observed.clip(min=1)
    prev = add(cost * matched) / add(matched).clip(min=1)
    mid = add(pct * seen) / observed.clip(min=1)
    save('band', present & (np.abs(cost - center) < .2))
    save('last_gap', present * np.abs(cost - prev))
    save('cheaper', present & (cost < prev) & (cost > prev - .5))
    save('tilt', pct * mid)
    save('rank_gap', present * np.abs(pct - mid))
    save('priority', present * (prob - add(prob) / n[g]))
    return pd.DataFrame(out, index=frame.index, copy=False)


def generate(day):
    frame = pd.read_parquet(cache / f'day_{day}.parquet', columns=fields)
    assert frame.search_id.is_monotonic_increasing
    result = build(frame)
    assert frame.index.equals(result.index) and np.isfinite(result.to_numpy()).all()
    path = folder / f'{day}.parquet'
    tmp = path.with_suffix('.tmp')
    result.to_parquet(tmp, index=False, compression='zstd')
    assert pd.read_parquet(tmp).equals(result)
    tmp.replace(path)
    return result.shape


if __name__ == '__main__':
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    folder.mkdir(exist_ok=True, parents=True)
    for day in days:
        start = monotonic()
        shape = generate(day)
        print(day, shape, round(monotonic() - start, 2), flush=True)

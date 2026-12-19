import numpy as np
import pandas as pd

from common import active, cache, read, sizes, standard
from compare import rows
from prepare import keys
from ranking import test_days
from ranking.blend import predict


def spread():
    raw = read(0, 'search_id pctr category')
    stats = raw.groupby('search_id', sort=False).agg(
        n=('pctr', 'size'), cat=('category', 'first'), sd=('pctr', 'std'))
    return stats[stats.n.between(25, 60)].groupby('cat').sd.median()


def synchronized(age, n):
    start = n.cumsum() - n
    result = np.zeros(len(age), dtype=bool)
    for k in np.unique(n):
        pos = start[n == k]
        for j in range(0, len(pos), 128):
            idx = pos[j:j + 128, None] + np.arange(k)
            gap = np.abs(age[idx][:, None, :] - age[idx][:, :, None])
            same = (gap < 4.5) & (np.abs(gap - np.rint(gap)) * 86400 < 60)
            result[idx] = same.sum(axis=2) > 1
    return result


def bonuses(day, median):
    frame = active(day, 'category price pctr item_age_days')
    prev = pd.read_parquet(cache / f'ranking/history/{day}.parquet', columns=['path_missing'])
    n = sizes(frame.search_id)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)

    def average(x):
        return (np.add.reduceat(x, start) / n)[group]

    age = frame.item_age_days.to_numpy()
    p = frame.pctr.to_numpy()
    newest = (age == np.minimum.reduceat(age, start)[group]) & (p < average(p))
    time = .45 * newest.astype('f') - .5 * synchronized(age, n).astype('f')
    past = .15 * standard(prev.path_missing.loc[frame.index], n).clip(-2.5, 2.5)
    sd = np.sqrt(average((p - average(p))**2) * n[group] / np.maximum(1, n[group] - 1))
    ratio = sd / frame.category.map(median).fillna(.04).to_numpy()
    level = standard(p, n).clip(-3, 3)
    price = standard(np.log1p(frame.price.to_numpy()), n).clip(-3, 3)
    scale = .14 * level * np.log(ratio.clip(min=.1)).clip(-1, 1)
    tilt = .4 * price * average(level * price)
    return frame[keys], np.column_stack((time, past, scale + tilt))


def scoring(day, median):
    frame, n = rows(day - 2 if day < 5 else 4, day)
    old = predict(day)
    parts = [bonuses(d, median) for d in ([day] if day < 5 else test_days)]
    assert pd.concat([r for r, _ in parts], ignore_index=True).equals(frame[keys])
    time, past, price = np.concatenate([a for _, a in parts]).T
    pred = old + time + past + price
    assert np.isfinite(pred).all() and len(pred) == n.sum()
    return frame, n, old, pred

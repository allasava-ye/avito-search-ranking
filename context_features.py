import numpy as np
import pandas as pd
import pyarrow as pa

from metric import sizes
from prepare import cache


folder = cache / 'v2/group'


def nearby(value, group):
    a = np.asarray(value)
    order = np.lexsort((a, group))
    diff = np.diff(a[order])
    diff[group[order[1:]] != group[order[:-1]]] = np.nan
    out = np.empty_like(a)
    out[order] = np.fmin(np.r_[diff, np.nan], np.r_[np.nan, diff])
    return out


def competition(n, price, age, prob, distance):
    names = 'p_local p_resid density age_density dominated cheaper fresher familiar p_cost p_age p_budget'
    out = np.empty((n.sum(), len(names.split())), dtype='f')
    starts = n.cumsum() - n
    for length in np.unique(n):
        pos = starts[n == length]
        for lo in range(0, len(pos), 256):
            index = pos[lo:lo+256, None] + np.arange(length)
            c, a, p, d = (values[index] for values in (price, age, prob, distance))
            gap = np.abs(c[:, :, None] - c[:, None, :])
            age_gap = np.abs(a[:, :, None] - a[:, None, :])
            similar = np.exp(-3 * gap)
            where = np.arange(length)
            similar[:, where, where] = 0
            den = similar.sum(2)
            center = p.mean(1, keepdims=True)
            local = ((similar @ p[:, :, None])[:, :, 0] + center) / (den + 1)
            better = p[:, None, :] > p[:, :, None]
            cheaper = c[:, None, :] <= c[:, :, None]
            newer = a[:, None, :] < a[:, :, None]
            closer = d[:, None, :] < d[:, :, None]
            weights = np.exp((p - p.max(1, keepdims=True)) * 20)
            weights /= weights.sum(1, keepdims=True)
            out[index] = np.stack([
                local, p - local, den, (age_gap < .12).sum(2) - 1,
                (better & cheaper & newer).sum(2), (better & cheaper).sum(2),
                (better & newer).sum(2), (better & closer).sum(2),
                c - (weights * c).sum(1, keepdims=True),
                a - (weights * a).sum(1, keepdims=True),
                d - (weights * d).sum(1, keepdims=True)
            ], axis=2)
    return dict(zip(names.split(), out.T))


def build(frame):
    n = sizes(frame.search_id)
    g = np.repeat(np.arange(len(n)), n)
    price, age, p = frame.price, frame.item_age_days, frame.pctr
    logprice = np.log1p(price)
    logage = np.log1p(age)
    viewed = frame.user_item_views_7d
    total = frame.user_logcat_views_7d
    last = frame.user_logcat_hours_since_view
    dist = frame.price_vs_user_logcat_median_7d.abs()
    title = frame.title.fillna('').str.lower()
    same = [g, title, price]
    scale = np.power(10, np.floor(np.log10(price.clip(lower=1))).astype('int64'))
    close = nearby(age, g)
    last_age = age * 24 - last
    x = {
        'batch_gap': close,
        'batch': close < .001,
        'price_gap': nearby(logprice, g),
        'round': (price % scale == 0),
        'roundness': sum((price % k == 0).astype('int8') for k in (10, 50, 100, 500, 1000, 5000)),
        'tail': price % 100,
        'duplicate': price.groupby(same, sort=False).transform('size'),
        'duplicate_p': p - p.groupby(same, sort=False).transform('max'),
        'cat_delta': total - total.groupby(g).transform('max'),
        'cat_share': total / total.groupby(g).transform('mean').clip(lower=1),
        'cat_freq': price.groupby([g, total, last], sort=False).transform('size') / n[g],
        'since_view': last_age,
        'new_since': last_age < 0,
        'revisit': viewed / (1 + frame.user_item_hours_since_view / 24),
        'last_item': frame.user_item_hours_since_view - last,
        'budget_rank': dist.groupby(g).rank(method='min'),
        'budget_delta': dist - dist.groupby(g).transform('median'),
        'budget_match': np.log1p(total) / (1 + dist),
        'seen_cost': logprice - logprice.where(viewed > 0).groupby(g).transform('mean'),
        'p_high': p.groupby(g).transform('median') > .17
    }
    x.update(competition(n, *(s.to_numpy(dtype='f') for s in (logprice, logage, p, dist))))
    return pd.DataFrame(x, dtype='float32').add_prefix('g_')


if __name__ == '__main__':
    pa.set_cpu_count(2)
    pa.set_io_thread_count(1)
    folder.mkdir(parents=True, exist_ok=True)
    for day in [0, 2, 1, 3, 4, *range(8, 13)]:
        fields = 'search_id price item_age_days title pctr user_logcat_views_7d user_item_views_7d'
        fields += ' user_logcat_hours_since_view user_item_hours_since_view price_vs_user_logcat_median_7d'
        frame = pd.read_parquet(cache / f'day_{day}.parquet', columns=fields.split())
        data = build(frame)
        assert data.index.equals(frame.index) and not np.isinf(data.to_numpy()).any()
        path = folder / f'{day}.parquet'
        tmp = path.with_suffix('.tmp')
        data.to_parquet(tmp, index=False, compression='zstd')
        tmp.replace(path)
        print(day, data.shape, flush=True)
        del frame, data

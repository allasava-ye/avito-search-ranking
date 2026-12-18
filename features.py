import numpy as np
import pandas as pd
import pyarrow as pa

from metric import sizes
from prepare import cache


def build(d, text):
    group = np.repeat(np.arange(d.search_id.nunique()), sizes(d.search_id))
    price = np.log1p(d.price)
    age = np.log1p(d.item_age_days)
    p = d.pctr
    x = {'pctr': p, 'price': d.price, 'age': d.item_age_days,
         'category': d.category, 'day': d.day}
    x.update({c: d[c] for c in d if c.startswith('user_') or c.startswith('price_vs_')})

    def compare(key, s):
        g = s.groupby(group, sort=False)
        avg = g.transform('mean')
        std = g.transform('std')
        x[key + '_rank'] = g.rank(pct=True)
        x[key + '_med'] = s - g.transform('median')
        x[key + '_z'] = (s - avg) / std.clip(lower=1e-6)
        x[key + '_gap'] = g.transform('max') - s
        x[key + '_std'] = std

    compare('prob', p)
    compare('cost', price)
    compare('fresh', age)
    gp = p.groupby(group, sort=False)
    x['size'] = gp.transform('size')
    x['prob_mean'] = gp.transform('mean')
    x['prob_share'] = p / gp.transform('sum').replace(0, np.nan)
    x['prob_cv'] = x['prob_std'] / x['prob_mean'].clip(lower=1e-6)
    x['prob_ties'] = p.groupby([group, p], sort=False).transform('size')
    order = np.lexsort((-p.to_numpy(), group))
    seq = group[order]
    ranked = pd.Series(p.to_numpy()[order])
    for offset, name in [(1, 'higher'), (-1, 'lower')]:
        diff = ranked.groupby(seq, sort=False).diff(offset)
        x['prob_' + name] = pd.Series(diff.to_numpy(), index=order).reindex(d.index)
    limit = ranked.groupby(seq, sort=False).nth(9)
    x['prob_tenth'] = p - pd.Series(limit.to_numpy(), index=seq[limit.index]).reindex(group).to_numpy()

    x['cost_zero'] = d.price == 0
    x['cost_popular'] = price.groupby([group, d.price], sort=False).transform('size')
    x['cost_low'] = price - price.groupby(group, sort=False).transform('min')
    for q in [.25, .75]:
        x[f'cost_q{int(q*100)}'] = price - price.groupby(group).quantile(q).to_numpy()[group]
    for cut in [1, 3, 7, 30]:
        x[f'fresh_{cut}'] = d.item_age_days <= cut
    x['fresh_min'] = age - age.groupby(group).transform('min')
    x['fresh_batch'] = age.groupby([group, d.item_age_days.astype(int)]).transform('size')

    delta = d.price_vs_user_logcat_median_7d
    seen = d.user_item_views_7d > 0
    x['hist_close'] = delta.abs()
    x['hist_price_missing'] = delta.isna()
    x['hist_rank'] = delta.abs().groupby(group).rank(pct=True)
    x['hist_sign'] = np.sign(delta)
    x['hist_seen'] = seen
    x['hist_count'] = seen.groupby(group).transform('sum')
    x['hist_ratio'] = d.user_item_views_7d / d.user_logcat_views_7d.clip(lower=1)
    x['hist_price_gap'] = (price - price.where(seen).groupby(group).transform('median')).abs()
    x['hist_time_missing'] = d.user_item_hours_since_view.isna()
    x['hist_pctr_seen'] = p * seen
    x['hist_log_count'] = np.log1p(d.user_views_7d)
    x['hist_log_cat'] = np.log1p(d.user_logcat_views_7d)
    x['hist_close_p'] = p / (1 + delta.abs())

    title = d.title.fillna('').str.lower()
    same = price.groupby([group, title], sort=False)
    x['txt_count'] = same.transform('size')
    x['txt_cost'] = price - same.transform('median')
    x['txt_cost_rank'] = same.rank(pct=True)
    x['txt_age'] = age - age.groupby([group, title], sort=False).transform('min')
    x['txt_p_diff'] = p - p.groupby([group, title], sort=False).transform('max')
    for c in ['txt_cover', 'txt_num_cover', 'txt_tri', 'txt_fuzzy', 'txt_tlen']:
        g = text[c].groupby(group, sort=False)
        x[c + '_rank'] = g.rank(pct=True)
        x[c + '_rel'] = text[c] - g.transform('mean')
    x['txt_match_p'] = x['prob_rank'] * text.txt_tri
    x['txt_price_diff'] = (price - price.where(text.txt_cover == 1).groupby(group).transform('median')).abs()
    x.update(text.items())
    data = pd.DataFrame(x, dtype='float32')
    assert not np.isinf(data.to_numpy()).any()
    return data


if __name__ == '__main__':
    pa.set_cpu_count(3)
    for day in [*range(5), *range(8, 13)]:
        frame = pd.read_parquet(cache / f'day_{day}.parquet')
        words = pd.read_parquet(cache / f'words_{day}.parquet')
        result = build(frame, words)
        result.to_parquet(cache / f'x_{day}.parquet', compression='zstd', index=False)
        print(day, result.shape, flush=True)
        del frame, words, result

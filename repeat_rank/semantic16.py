import os
import sys
import gc
from pathlib import Path
from time import monotonic

os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  VECLIB_MAXIMUM_THREADS='1', OMP_WAIT_POLICY='PASSIVE')

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import lightgbm as lgb

from metric import sizes, ideal, evaluate

pa.set_cpu_count(2)
pa.set_io_thread_count(1)
root = Path('.cache')
out = root / 'sixteenth' / 'semantic'

tables = {
    'x_{}': (
        'category size pctr price age user_views_7d user_item_views_7d user_item_hours_since_view '
        'user_logcat_views_7d user_logcat_view_share_7d user_logcat_hours_since_view '
        'user_logcat_median_view_price_7d price_vs_user_logcat_median_7d '
        'hist_count hist_close hist_rank hist_ratio hist_price_gap hist_close_p '
        'prob_rank prob_z prob_gap prob_std prob_higher prob_lower cost_rank cost_med cost_z '
        'cost_std cost_popular fresh_rank fresh_med fresh_z txt_qlen txt_tlen txt_twords txt_caps '
        'txt_count txt_cost txt_tri txt_tri_rank txt_tri_rel txt_tri_cover txt_fuzzy txt_fuzzy_min '
        'txt_match_p txt_cover txt_num_cover txt_num_conflict txt_punct txt_latin'
    ),
    'local_{}': (
        'local_common local_extra local_extra_freq local_best local_mean local_gap local_cheaper'
    ),
    'v2/text/{}': (
        'w_start w_phrase w_bag w_rare w_rarest w_precision w_gap w_rank w_relative '
        'w_num_extra w_num_diff w_accessory w_condition w_authenticity w_defect'
    ),
    'v2/group/{}': (
        'g_batch_gap g_price_gap g_roundness g_tail g_since_view g_revisit g_last_item '
        'g_budget_rank g_budget_delta g_budget_match g_seen_cost g_p_resid g_density g_age_density '
        'g_cheaper g_fresher g_familiar g_p_cost g_p_age g_p_budget'
    ),
    'semantic_{}': 'sem_cos',
    'v2/cross/{}': 'cross'
}


def groups(day):
    cols = ['search_id', 'pctr'] + (['target'] if day < 5 else [])
    frame = pd.read_parquet(root / f'day_{day}.parquet', columns=cols)
    n = sizes(frame.search_id)
    assert len(n) == frame.search_id.nunique()
    if day < 5:
        good = frame.groupby('search_id', sort=False).target.transform('max').to_numpy() > 0
        y = frame.target.to_numpy('i')[good]
        n = n[good[n.cumsum() - n]]
    else:
        good = np.ones(len(frame), dtype=bool)
        y = np.zeros(len(frame), 'i')
    assert good.sum() == n.sum()
    return good, y, n, frame.pctr.to_numpy('f')[good]


def features(day, mask, n, p):
    x = {}
    keep = pa.array(mask)
    for fmt, cols in tables.items():
        path = root / (fmt.format(day) + '.parquet')
        table = pq.read_table(path, columns=cols.split(), use_threads=False)
        assert len(table) == len(mask)
        if day < 5:
            table = table.filter(keep)
        for key in table.column_names:
            x[key] = table[key].to_numpy().astype('f', copy=False)
        del table
    assert np.array_equal(x['pctr'], p) and np.array_equal(x['size'], n.repeat(n))
    assert np.array_equal(np.isnan(x['cross']), np.isnan(x['sem_cos']))
    g = np.arange(len(n)).repeat(n)
    rank = x['prob_rank']
    gr = pd.Series(p).groupby(g, sort=False)
    x['n_better'] = gr.rank(method='min', ascending=False).to_numpy('f') - 1
    x['scaled_gap'] = x['prob_gap'] / (x['prob_std'] + .001)
    x['scaled_med'] = (p - gr.transform('median').to_numpy()) / (x['prob_std'] + .001)
    logit = np.log((.002 + p) / (1.002 - p))
    x['rel_logit'] = logit - pd.Series(logit).groupby(g, sort=False).transform('mean').to_numpy()
    for key in ['sem_cos', 'cross']:
        value = x[key]
        group = pd.Series(value).groupby(g, sort=False)
        diff = value - group.transform('mean').to_numpy()
        x[key + '_diff'] = diff
        x[key + '_gap'] = value - group.transform('max').to_numpy()
        x[key + '_z'] = diff / group.transform('std').clip(lower=.0001).to_numpy()
        pos = group.rank(pct=True).to_numpy('f')
        x[key + '_rank'] = pos
        x[key + '_p'] = pos * rank
    text = .33 * x['sem_cos_rank'] + .33 * x['cross_rank'] + .19 * x['txt_tri_rank'] + .15 * x['w_rank']
    x['quality'] = text
    x['agreement'] = np.minimum(x['sem_cos_rank'], x['cross_rank'])
    x['quality_p'] = rank * text
    x['quality_rank'] = pd.Series(text).groupby(g, sort=False).rank(pct=True).to_numpy('f')
    x['quality_logit'] = .41 * np.log((rank + .07) / (1.09 - rank)) + 1.65 * text
    price = np.log1p(x['price'])
    distance = np.nan_to_num(x['hist_close'])
    weights = np.exp(5 * np.nan_to_num(text) + 1.8 * rank)
    start = n.cumsum() - n
    weights /= np.add.reduceat(weights, start)[g]
    for key, v in [('price', price), ('distance', distance), ('age', np.log1p(x['age']))]:
        x[key + '_weighted'] = v - np.add.reduceat(v * weights, start)[g]
    x['near_budget'] = rank / (1 + distance)
    x['quality_budget'] = text / (1 + distance)
    x['history_p'] = x['user_logcat_view_share_7d'] * rank
    x['rank_fresh'] = rank - .22 * x['fresh_rank']
    return x


def matrix(days):
    parts = [groups(day) for day in days]
    y = np.concatenate([a[1] for a in parts])
    n = np.concatenate([a[2] for a in parts])
    offset = 0
    for day, (mask, _, counts, p) in zip(days, parts, strict=True):
        x = features(day, mask, counts, p)
        if not offset:
            names = list(x)
            data = np.empty((len(y), len(names)), dtype='f', order='F')
        assert names == list(x)
        for k, key in enumerate(names):
            data[offset:offset + len(p), k] = x[key]
        offset += len(p)
        del x
    assert len(y) == offset == n.sum()
    return data, names, n, y


def train(day, methods):
    start = monotonic()
    x, names, n, y = matrix(range(min(day - 1, 5)))
    print(day, x.shape, 'read', round(monotonic() - start, 1), flush=True)
    u = y / np.repeat(ideal(y, n), n)
    configs = {
        'ce': ('cross_entropy', u, 15, 145, .055, 112),
        'xe': ('rank_xendcg', y, 23, 140, .061, 95),
        'click': ('binary', y > 0, 27, 105, .062, 79)
    }
    models = {}
    matrix_set = lgb.Dataset(x, feature_name=names, categorical_feature=['category'], group=n)
    for key in methods:
        objective, labels, leaves, rounds, rate, seed = configs[key]
        args = dict(objective=objective, num_leaves=leaves, min_data_in_leaf=285, lambda_l2=6.,
                    max_bin=85, learning_rate=rate, seed=seed, verbosity=-1, deterministic=True,
                    force_col_wise=True, feature_fraction=.80, bagging_freq=1, bagging_fraction=.90,
                    label_gain=[0, 1, 2, 3], num_threads=2, metric='None')
        matrix_set.set_label(labels.astype('f'))
        models[key] = lgb.train(args, matrix_set, num_boost_round=rounds)
        print(day, key, 'fit', round(monotonic() - start, 1), flush=True)
    del matrix_set, x
    gc.collect()
    chunks = []
    for d in ([day] if day < 5 else range(8, 13)):
        xx, keys, m, yt = matrix([d])
        assert keys == names
        chunks.append(np.array([model.predict(xx, raw_score=True, num_threads=2)
                                for model in models.values()], dtype='f'))
        del xx
    preds = np.hstack(chunks)
    z = preds.mean(axis=0)
    if day < 5:
        for name, pred in zip([*methods, 'mix'], [*preds, z], strict=True):
            ctr = pred - np.repeat(np.add.reduceat(pred, m.cumsum() - m) / m, m)
            print(day, name, len(m), round(evaluate(yt, m, pred).mean(), 8),
                  'std', round(float(ctr.std()), 5), flush=True)
    assert np.isfinite(z).all() and z.shape == ({2: 199082, 3: 201847, 4: 214698, 8: 979632}[day],)
    np.save(out / f'score_{day}.npy', z.astype('f'))
    print(day, z.shape, 'done', round(monotonic() - start, 1), flush=True)


if __name__ == '__main__':
    out.mkdir(parents=True, exist_ok=True)
    for d in map(int, sys.argv[1:] or [2, 3, 4, 8]):
        train(d, ['ce', 'xe', 'click'])

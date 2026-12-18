import argparse
import gc
import resource
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import expit

from metric import evaluate, ideal, sizes
from prepare import cache, keys


pa.set_cpu_count(3)
threads = 4
base = ['pctr', 'price', 'age', 'category']
history = ('user_', 'price_vs_', 'hist_')
extra = ('prob_', 'size', 'cost_', 'fresh_')
splits = {'dev': [(0, 2), (1, 3)], 'hold': [(2, 4)], 'gap': [(0, 4), (3, 4)], 'test': [(4, 8)]}


def columns(frame, block):
    block = block.split('+')[0]
    raw = base + [c for c in frame if c.startswith(('user_', 'price_vs_'))]
    if block == 'slim':
        return raw + (
            'prob_rank prob_z prob_gap prob_std prob_mean prob_higher prob_lower size '
            'cost_rank cost_med cost_z cost_popular fresh_rank fresh_med fresh_batch '
            'hist_close hist_rank hist_ratio hist_count hist_price_gap hist_close_p '
            'txt_qlen txt_tlen txt_twords txt_caps txt_punct txt_new txt_orig '
            'txt_cover txt_order txt_tri txt_tri_cover txt_num_cover txt_num_conflict '
            'txt_tnum txt_code_cover txt_fuzzy txt_fuzzy_min txt_root txt_look txt_translit '
            'txt_prefix txt_exact txt_count txt_tri_rank txt_tri_rel txt_match_p txt_cost'
        ).split()
    if block == 'raw':
        return raw
    if block == 'context':
        return raw + [c for c in frame if c.startswith(extra)]
    exclude = {
        'notext': ('txt_', 'idf_', 'sem_', 'local_'), 'nohist': history, 'noprice': ('cost_', 'fresh_', 'price', 'age'),
        'noprob': ('prob_', 'pctr', 'hist_pctr', 'hist_close_p', 'txt_match_p', 'txt_p_diff', 'sem_p'),
        'notime': ('user_item_hours', 'user_logcat_hours', 'hist_time'),
        'noage': ('age', 'fresh_', 'txt_age'),
        'nocost': ('price', 'cost_', 'hist_close', 'hist_price', 'hist_rank', 'hist_sign', 'user_logcat_median', 'txt_cost', 'txt_price', 'local_gap', 'local_cheaper', 'local_near'),
        'nocontext': ('prob_', 'size', 'cost_', 'fresh_', 'txt_match_p', 'txt_p_diff'),
        'relative': ('user_views', 'user_logcat_views', 'user_item_hours', 'user_logcat_hours',
                     'hist_log_', 'hist_time')
    }.get(block, ())
    return [c for c in frame if (c != 'day' or block == 'withday') and not c.startswith(exclude)]


def load_day(day, end, block, all_rows=False):
    if all_rows and 'semantic' in block:
        raise ValueError('векторы обучающих дней посчитаны только для активных выдач')
    df = pd.read_parquet(cache / f'day_{day}.parquet', columns=keys + (['target'] if day < 5 else []))
    n = sizes(df.search_id)
    keep = np.ones(len(df), bool)
    if day < 5 and not all_rows:
        keep = np.repeat(ideal(df.target.to_numpy(), n) > 0, n)
    path = cache / f'x_{day}.parquet'
    use = columns(pq.read_schema(path).names, block)
    x = pd.read_parquet(path, columns=use).loc[keep].reset_index(drop=True)
    for name in block.split('+'):
        if name in ['semantic', 'idf', 'past', 'local', 'counts']:
            prefix = f'{name}_{end}' if name in ['idf', 'past', 'counts'] else name
            features = pd.read_parquet(cache / f'{prefix}_{day}.parquet')
            x = pd.concat([x, features.loc[keep].reset_index(drop=True)], axis=1)
    if 'sem_cos' in x:
        assert x.sem_cos.isna().mean() < .001
        group = np.repeat(np.arange(len(n)), n)[keep]
        g = x.sem_cos.groupby(group)
        x['sem_rank'] = g.rank(pct=True).astype('float32')
        x['sem_diff'] = x.sem_cos - g.transform('mean')
        x['sem_gap'] = g.transform('max') - x.sem_cos
        if 'prob_rank' in x:
            x['sem_p'] = x.sem_rank * x.prob_rank
    return x, df.loc[keep].reset_index(drop=True)


def dataset(days, end, block, all_rows=False):
    xs, ds = zip(*(load_day(day, end, block, all_rows) for day in days))
    x = pd.concat(xs, ignore_index=True)
    df = pd.concat(ds, ignore_index=True)
    group = sizes(df.search_id)
    return x, df, group


def lgb_predictions(x, y, n, v, method, steps, seed):
    import lightgbm as lgb

    z = y / np.repeat(ideal(y, n).clip(min=1), n)
    weight = None
    target = z
    obj = 'regression'
    variant = {
        'small': (15, 350, .07, .85, 10),
        'deep': (63, 180, .055, .8, 8),
        'slow': (31, 300, .035, .8, 8)
    }
    leaves, leaf, lr, frac, reg = variant.get(method.split('_')[-1], (31, 220, .07, .9, 6))
    if method.startswith('rank'):
        obj = 'lambdarank'
        target = y
    if method in ['event', 'contact', 'all', 'conditional']:
        obj = 'binary'
        target = (y > 0) if method in ['event', 'all'] else (y == 3)
        if method == 'conditional':
            x, target = x.loc[y > 0], target[y > 0]
            leaves, leaf = 7, 100
    if method.startswith('ce'):
        obj = 'cross_entropy'
    if method == 'weighted':
        weight = 35 / np.repeat(n, n)
    if method == 'gain':
        target = y
    cut = {'rank10': 10, 'rank20': 20}.get(method, 13)
    params = dict(objective=obj, num_leaves=leaves, min_data_in_leaf=leaf, learning_rate=lr,
                  feature_fraction=frac, lambda_l2=reg, max_bin=127, seed=seed, verbosity=-1,
                  force_col_wise=True, num_threads=threads, metric='None', label_gain=[0, 1, 2, 3],
                  lambdarank_truncation_level=cut, eval_at=[10], deterministic=True)
    data = lgb.Dataset(x, label=target, weight=weight, group=n if obj == 'lambdarank' else None,
                       categorical_feature=['category'])
    model = lgb.train(params, data, num_boost_round=steps[-1])
    start = 0
    raw = np.zeros(len(v))
    for step in steps:
        raw += model.predict(v, start_iteration=start, num_iteration=step-start, raw_score=True,
                             num_threads=threads)
        start = step
        yield expit(raw) if obj in ['binary', 'cross_entropy'] else raw.copy()


def predictions(x, y, n, v, method, steps, seed):
    if method == 'net':
        from net import predict
        return predict(x, y, n, v, steps, seed)
    if method.startswith(('cat', 'xgb', 'softmax')):
        from other import predict
        return predict(x, y, n, v, method, steps, seed, threads)
    return lgb_predictions(x, y, n, v, method, steps, seed)


def run(end, day, block, methods, steps, seed):
    folder = cache / f'{end}_{day}'
    folder.mkdir(exist_ok=True)
    start = time.monotonic()
    x, train, n = dataset(range(end + 1), end, block, methods == ['all'])
    y = train.target.to_numpy()
    del train
    v, valid, m = dataset([day] if day < 5 else range(8, 13), end, block)
    assert list(x) == list(v)
    keyfile = folder / 'rows.parquet'
    if keyfile.exists():
        assert pd.read_parquet(keyfile).equals(valid)
    else:
        valid.to_parquet(keyfile, index=False)
    print(end, day, block, x.shape, v.shape, 'чтение', round(time.monotonic() - start, 1))
    fit(x, y, n, v, valid, m, folder, day, block, methods, steps, seed)


def fit(x, y, n, v, valid, m, folder, day, block, methods, steps, seed):
    if day < 5:
        labels = valid.target.to_numpy()
        assert len(m) == {2: 5958, 3: 5938, 4: 6397}[day]
    for method in methods:
        start = time.monotonic()
        tag = f'{method}-{block}-{seed}'
        pred = {}
        scores = []
        for step, values in zip(steps, predictions(x, y, n, v, method, steps, seed), strict=True):
            assert np.isfinite(values).all()
            pred[str(step)] = values
            if day < 5:
                scores.append(evaluate(labels, m, values).mean())
        path = folder / f'{tag}.npz'
        if path.exists():
            with np.load(path) as old:
                pred = {**old, **pred}
        np.savez(path, **pred)
        duration = round(time.monotonic() - start, 2)
        peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2)
        print(tag, duration, 'с', peak, 'мб', ' '.join(f'{s}={q:.6f}' for s, q in zip(steps, scores)))
        with (folder / 'times.csv').open('a') as log:
            print(tag, duration, peak, sep=',', file=log)
        gc.collect()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=splits)
    parser.add_argument('blocks', nargs='+')
    parser.add_argument('--methods', nargs='+', default=['rank', 'reg'])
    parser.add_argument('--steps', nargs='+', type=int, default=[25, 50, 80, 120, 180])
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    assert args.steps == sorted(set(args.steps)) and args.steps[0] > 0
    assert 'all' not in args.methods or args.methods == ['all']
    for block in args.blocks:
        for end, day in splits[args.stage]:
            run(end, day, block, args.methods, args.steps, args.seed)
            gc.collect()

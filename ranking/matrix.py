import numpy as np
import pandas as pd

from metric import sizes
from prepare import cache


base = {
    'x': ('category pctr price age user_item_views_7d user_logcat_views_7d user_item_hours_since_view '
          'user_logcat_hours_since_view price_vs_user_logcat_median_7d prob_rank prob_z prob_gap '
          'prob_std cost_rank cost_med fresh_rank fresh_med hist_close hist_rank txt_tlen txt_tri '
          'txt_cover txt_num_cover txt_num_conflict txt_fuzzy txt_fuzzy_min txt_count txt_exact '
          'txt_tnum txt_twords txt_tri_rank txt_translit txt_code_cover size'),
    'semantic': 'sem_cos',
    'v2/cross': 'cross',
    'v2/exposure': 'exp_local_count exp_profile_count exp_local_overlap',
    'v2/text': 'w_rare w_num_extra w_soft_min w_phrase w_rank',
}
context = {
    'ranking/sequence': 'seq_n_better seq_logit seq_p_to_med seq_all_cohort',
    'ranking/neighbors': 'nb_peer_p nb_pressure nb_cluster nb_popular_shape nb_popular_price nb_seen_product',
    'v2/group': 'g_p_local g_budget_rank g_familiar g_fresher g_budget_delta g_revisit g_density g_last_item',
    'v2/text': 'w_gap w_relative',
    'v2/exposure': 'exp_item_count exp_local_minutes exp_item_minutes exp_profile_overlap',
    'ranking/value': 'val_interest_rank val_typical',
}
details = {
    'v2/text': 'w_accessory w_condition w_used w_defect w_precision w_authenticity',
    'v2/group': 'g_p_cost g_p_age g_p_budget g_age_density g_dominated',
    'ranking/neighbors': 'nb_peer_budget nb_seen_strength nb_weighted_query',
    'x': ('user_views_7d user_logcat_median_view_price_7d user_logcat_view_share_7d '
          'txt_qlen txt_qwords txt_new cost_z fresh_z prob_lower txt_match_p'),
}


def features(day, training=False):
    columns = ['search_id', 'target'] if day < 5 else ['search_id']
    rows = pd.read_parquet(cache / f'day_{day}.parquet', columns=columns)
    if day < 5:
        rows = rows.loc[rows.groupby('search_id', sort=False).target.transform('max') > 0]
    n = sizes(rows.search_id)
    groups = np.repeat(np.arange(len(n)), n)

    def read(name, names=None):
        prefix = 'train_' if training and name == 'ranking/value' else ''
        path = cache / name / f'{prefix}{day}.parquet'
        if name in ('x', 'semantic'):
            path = cache / f'{name}_{day}.parquet'
        data = pd.read_parquet(path, columns=names.split() if names else None)
        if name == 'ranking/history':
            data = data.drop(columns='history_delta')
        return data.loc[rows.index].reset_index(drop=True).astype('f')

    x = pd.concat([read(k, v) for k, v in base.items()], axis=1)
    for key in ('cross', 'sem_cos', 'age'):
        x[key + '_pct'] = x[key].groupby(groups).rank(pct=True).astype('f')
    parts = [x, *(read(k, v) for k, v in context.items())]
    for key in ('cross', 'sem_cos', 'txt_tri', 'price', 'age'):
        v = np.log1p(x[key]) if key in ('price', 'age') else x[key]
        by = v.groupby(groups, sort=False)
        parts.append(((v - by.transform('mean')) / by.transform('std').clip(lower=.001)).rename(key + '_norm'))
    parts.extend(read(k, v) for k, v in details.items())
    parts.extend(read('ranking/' + k) for k in ('history', 'affinity', 'variants', 'innovation'))
    x = pd.concat(parts, axis=1, verify_integrity=True).astype('f')
    return x, n, rows.target.to_numpy() if day < 5 else None


def training(day):
    end = day - 2 if day < 5 else 4
    xs, ns, ys = zip(*(features(d, training=True) for d in range(end + 1)))
    return pd.concat(xs, ignore_index=True), np.concatenate(ns), np.concatenate(ys)

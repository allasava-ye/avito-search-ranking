import gc
import sys
from time import monotonic

import lightgbm as lg
import numpy as np
import pandas as pd
from common9 import days, raw, seventh, train_days

from metric import ideal, sizes
from prepare import cache

cols = {
    'x_{}': (
        'category pctr price age user_item_views_7d user_logcat_views_7d user_item_hours_since_view '
        'user_logcat_hours_since_view price_vs_user_logcat_median_7d prob_rank prob_z prob_gap prob_std '
        'cost_rank cost_med cost_z fresh_rank fresh_z fresh_med hist_close hist_rank txt_tlen txt_tri txt_cover '
        'txt_num_cover txt_num_conflict txt_fuzzy txt_fuzzy_min txt_count txt_exact txt_tnum txt_twords '
        'txt_tri_rank txt_translit txt_code_cover size txt_compact txt_unit_cover txt_qnum txt_qlen txt_qwords '
        'txt_new txt_orig prob_mean cost_std prob_ties hist_count user_views_7d txt_precision txt_jac txt_order '
        'txt_prefix txt_masked txt_caps txt_punct txt_price_diff txt_latin txt_matches txt_match_p'
    ),
    'v2/text/{}': (
        'w_rare w_num_extra w_soft_min w_phrase w_rank w_used w_defect w_precision w_accessory w_condition '
        'w_authenticity w_audience w_gap w_model w_partial w_num_dist'
    ),
    'v2/exposure/{}': (
        'exp_local_count exp_profile_count exp_local_overlap exp_item_count exp_local_minutes exp_item_minutes '
        'exp_profile_overlap'
    ),
    'v2/group/{}': (
        'g_budget_rank g_budget_delta g_last_item g_density g_age_density g_dominated g_round g_p_cost g_p_age '
        'g_p_budget g_familiar g_revisit g_price_gap g_fresher'
    ),
    'ranking/neighbors/{}': (
        'nb_peer_p nb_pressure nb_cluster nb_popular_shape nb_popular_price nb_seen_product nb_peer_budget '
        'nb_seen_strength nb_weighted_query'
    ),
    'ranking/history/{}': (
        'path_steps path_distinct path_missing path_numeric path_cost path_history path_prior path_seen '
        'path_promoted path_recurring path_overlap'
    ),
    'ranking/affinity/{}': 'aff_band aff_focus aff_fresh aff_budget_gap aff_priority aff_rank_gap aff_tilt',
    'ranking/variants/{}': (
        'var_part var_pack var_template var_discount var_margin var_dominated var_role_cost var_unit_cost '
        'var_variants var_peers'
    ),
    'ranking/innovation/{}': (
        'inn_prior inn_base inn_count inn_delta inn_lift inn_flips inn_local inn_drift inn_exact inn_shock'
    ),
    'ranking/sequence/{}': 'seq_all_cohort seq_logit',
}


def features(k, training):
    f = raw(k, all_rows=training)
    n = sizes(f.search_id)
    if training:
        y = f.target.to_numpy()
        live = ideal(y, n)
        part = (live > 0) | (np.random.default_rng(814 + k).random(len(n)) < 0.32)
        f = f.loc[np.repeat(part, n)]
        n = n[part]
        weight = np.where(live[part] > 0, 1.0, 1.0 / 0.32)
    tables = []
    for path, fields in cols.items():
        tab = pd.read_parquet(cache / (path.format(k) + '.parquet'), columns=fields.split())
        tables.append(tab.iloc[f.index].reset_index(drop=True).astype('f'))
    x = pd.concat(tables, axis=1)
    if training:
        y = f.target.to_numpy()
        label = y / np.repeat(ideal(y, n).clip(1), n)
        return x, n, label, weight
    return x


def train(d):
    start = monotonic()
    sources = [features(k, True) for k in train_days(d)]
    x, n, y, w = [
        pd.concat(a, ignore_index=True) if isinstance(a[0], pd.DataFrame) else np.concatenate(a)
        for a in zip(*sources, strict=True)
    ]
    del sources
    gc.collect()
    s = np.cumsum(n) - n
    group = np.repeat(np.arange(len(s), dtype='i4'), n)
    base = dict(
        num_leaves=18,
        learning_rate=0.087,
        max_bin=63,
        lambda_l2=5,
        min_data_in_leaf=200,
        num_threads=2,
        force_col_wise=True,
        feature_fraction=0.72,
        seed=254,
        verbosity=-1,
    )
    train = lg.Dataset(x, label=y, weight=w[group], params=base)
    model = lg.train(dict(**base, objective='cross_entropy'), train, num_boost_round=114)
    del train, x
    gc.collect()
    parts = [model.predict(features(k, False), raw_score=True, num_threads=2) for k in days(d)]
    np.savez(seventh / f'outside_{d}.npz', joint114=np.concatenate(parts).astype('f'))
    print('outside', d, round(monotonic() - start, 1), flush=True)


if __name__ == '__main__':
    for day in map(int, sys.argv[1:]):
        train(day)
        gc.collect()

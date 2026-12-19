import numpy as np
import pandas as pd

from common import active, cache, sizes, standard


inputs = {
    'x_{}': (
        'category pctr price age user_item_views_7d user_logcat_views_7d '
        'user_item_hours_since_view user_logcat_hours_since_view price_vs_user_logcat_median_7d '
        'prob_rank prob_z prob_gap prob_std cost_rank cost_med fresh_rank fresh_med hist_close '
        'hist_rank txt_tlen txt_tri txt_cover txt_num_cover txt_num_conflict txt_fuzzy '
        'txt_fuzzy_min txt_count txt_exact txt_tnum txt_twords txt_tri_rank txt_translit '
        'txt_code_cover size txt_compact txt_unit_cover txt_qnum txt_qlen txt_qwords txt_new '
        'txt_orig cost_z fresh_z prob_mean cost_std prob_ties hist_count user_views_7d '
        'txt_precision txt_jac txt_order txt_prefix txt_masked txt_caps txt_punct txt_price_diff '
        'txt_latin txt_matches txt_match_p'),
    'semantic_{}': 'sem_cos',
    'v2/cross/{}': 'cross',
    'v2/text/{}': (
        'w_rare w_num_extra w_soft_min w_phrase w_rank w_used w_defect w_precision w_accessory '
        'w_condition w_authenticity w_audience w_gap w_model w_partial w_num_dist'),
    'v2/exposure/{}': (
        'exp_local_count exp_profile_count exp_local_overlap exp_item_count exp_local_minutes '
        'exp_item_minutes exp_profile_overlap'),
    'v2/group/{}': (
        'g_budget_rank g_budget_delta g_last_item g_density g_age_density g_dominated g_round '
        'g_p_cost g_p_age g_p_budget g_familiar g_revisit g_price_gap g_fresher'),
    'ranking/neighbors/{}': (
        'nb_peer_p nb_pressure nb_cluster nb_popular_shape nb_popular_price nb_seen_product '
        'nb_peer_budget nb_seen_strength nb_weighted_query'),
    'ranking/history/{}': (
        'path_steps path_distinct path_missing path_numeric path_cost path_history path_prior '
        'path_seen path_promoted path_recurring path_overlap history_delta'),
    'ranking/affinity/{}': (
        'aff_band aff_focus aff_fresh aff_budget_gap aff_priority aff_rank_gap aff_tilt'),
    'ranking/variants/{}': (
        'var_part var_pack var_template var_discount var_margin var_dominated var_role_cost '
        'var_unit_cost var_variants var_peers'),
    'ranking/innovation/{}': (
        'inn_prior inn_base inn_count inn_delta inn_lift inn_flips inn_local inn_drift inn_exact '
        'inn_shock'),
    'ranking/sequence/{}': 'seq_all_cohort seq_logit'
}

context = {
    'x_{}': (
        'price age category cost_rank cost_med cost_z cost_std fresh_rank fresh_z fresh_3 fresh_7 '
        'size txt_qlen txt_qwords txt_tlen txt_count txt_num_cover txt_num_conflict txt_tri '
        'txt_tri_rank txt_code_cover txt_precision txt_cover txt_look txt_root txt_translit '
        'txt_tnum txt_fuzzy txt_unit_cover txt_new txt_orig txt_latin txt_caps txt_punct '
        'txt_exact txt_first'),
    'v2/text/{}': (
        'w_precision w_gap w_rare w_num_extra w_soft_min w_phrase w_accessory w_condition w_used '
        'w_defect w_authenticity w_audience w_num_dist w_model w_first'),
    'v2/group/{}': 'g_batch_gap g_round g_duplicate g_density g_age_density',
    'ranking/variants/{}': (
        'var_part var_pack var_modifier var_alternatives var_template var_unit_cost var_role_cost')
}


def features(day, fields, index=None):
    blocks = []
    for path, names in fields.items():
        tab = pd.read_parquet(cache / (path.format(day) + '.parquet'), columns=names.split())
        if index is not None:
            tab = tab.loc[index].reset_index(drop=True)
        blocks.append(tab.astype('f'))
    return pd.concat(blocks, axis=1)


def single(d):
    f = active(d, 'query')
    n = sizes(f.search_id)
    x = features(d, inputs, f.index)
    for k in ('cross', 'sem_cos', 'txt_tri', 'w_precision', 'age', 'price',
              'path_missing', 'nb_pressure', 'txt_tlen', 'g_density'):
        v = x[k].to_numpy(dtype=float)
        if k in ('price', 'age'):
            v = np.log1p(v)
        x[k + '_std'] = standard(v, n).clip(-4, 4).astype('f')
    return f.reset_index(drop=True), n, x

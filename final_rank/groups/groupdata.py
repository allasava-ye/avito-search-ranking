import gc
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from common9 import raw
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from metric import sizes

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
folder = Path('.cache/step7/groups')
work = Path(os.environ.get('AVITO_GROUP_WORK', folder))
source = Path('.cache/step6')
segments = Path('.cache/step8')
segments.mkdir(exist_ok=True, parents=True)
folder.mkdir(exist_ok=True, parents=True)

core = (
    'category pctr price age user_item_views_7d user_logcat_views_7d user_item_hours_since_view '
    'user_logcat_hours_since_view price_vs_user_logcat_median_7d prob_rank prob_z prob_gap prob_std cost_rank '
    'cost_med fresh_rank fresh_med hist_close hist_rank txt_tlen txt_tri txt_cover txt_num_cover '
    'txt_num_conflict txt_fuzzy txt_fuzzy_min txt_count txt_exact txt_twords txt_tri_rank txt_translit '
    'txt_code_cover size txt_unit_cover txt_qnum txt_qlen txt_qwords cost_z fresh_z prob_mean cost_std '
    'prob_ties hist_count user_views_7d txt_precision txt_jac txt_order txt_prefix txt_caps txt_punct '
    'txt_price_diff sem_cos cross w_rare w_num_extra w_soft_min w_phrase w_used w_defect w_precision '
    'w_accessory w_condition w_authenticity w_audience w_model w_partial w_num_dist exp_local_count '
    'exp_profile_count exp_local_overlap exp_item_count exp_local_minutes exp_item_minutes exp_profile_overlap '
    'g_budget_rank g_budget_delta g_last_item g_density g_age_density g_dominated g_round g_p_cost g_p_age '
    'g_p_budget g_familiar g_revisit g_price_gap g_fresher nb_peer_p nb_pressure nb_cluster nb_popular_shape '
    'nb_popular_price nb_seen_product nb_peer_budget nb_seen_strength nb_weighted_query path_steps '
    'path_distinct path_missing path_numeric path_cost path_history path_prior path_seen path_promoted '
    'path_recurring path_overlap aff_band aff_focus aff_fresh aff_budget_gap aff_priority aff_rank_gap aff_tilt '
    'var_part var_pack var_template var_discount var_margin var_dominated var_role_cost var_unit_cost '
    'var_variants var_peers inn_prior inn_count inn_delta inn_lift inn_flips inn_local inn_drift inn_exact '
    'inn_shock cross_std sem_cos_std txt_tri_std w_precision_std age_std price_std path_missing_std '
    'nb_pressure_std txt_tlen_std vol_price vol_age vol_history vol_vocab vol_embedding vol_exact time_new '
    'time_low time_repeat price_logit cos_lex text_excess match_price past_relative seen_candidate interest '
    'repeat_rel competition cost_integer cost_tail pctr_zero similar_price same_name excess above log_words'
).split()
more = (
    'quality sim_delta graph_logprice graph_prob graph_cross graph_view graph_budget graph_age graph_lex '
    'graph_better graph_rare graph_tight close_logprice close_prob close_view close_budget close_age close_lex '
    'close_rare close_tight dense_var closest mini unique premium density_p density_cross rel_view alt_match '
    'other_price rivals recall_qual rel_quality rel_sim0 rel_sim_white rel_sim_delta rel_density rel_dense_w '
    'rel_graph_logprice rel_close_logprice rel_closest rel_mini rel_other_norm rel_graph_rare rel_diff_qual'
).split()


def views(d, z, n):
    text = np.load(source / f'text_{d}.npz')
    index = text['ix']
    a = text['t'].astype('f')
    a -= np.load(source / 'basis.npz')['mean']
    a /= np.linalg.norm(a, axis=1, keepdims=True).clip(0.0001)
    assert len(index) == sum(n)
    v = np.nan_to_num(
        z[['price', 'age', 'cross_std', 'txt_tri_std', 'past_relative', 'prob_z', 'sem_cos_std']].to_numpy(
            dtype='f'
        )
    )
    v[:, :2] = np.log1p(v[:, :2].clip(min=0))
    labels = np.zeros((len(z), 3), dtype='i2')
    for s, k in zip(n.cumsum() - n, n, strict=True):
        if k < 3:
            continue
        sl = slice(s, s + k)
        emb = a[index[sl]]
        sem = np.maximum(0.0, 1.0 - emb @ emb.T)
        f = v[sl]
        price, age, cross, tri, hist, p, rel = np.abs(f[:, None, :] - f[None, :, :]).transpose(2, 0, 1)
        scale = np.minimum(price, 3.0)
        near = sem + 0.22 * scale
        similar = 0.08 * sem + scale + 0.11 * np.log1p(age)
        role = 0.16 * scale + 0.12 * sem + 0.1 * hist + 0.13 * (cross + rel + tri) + 0.08 * p
        for j, dist in enumerate([near, similar, role]):
            x = np.sqrt(squareform(dist, checks=False))
            count = max(2, round(k ** (0.62 if j == 0 else 0.45)))
            labels[sl, j] = fcluster(linkage(x, method='average'), count, criterion='maxclust') - 1
    return labels


def build(d):
    path = work / f'data{d}.npz'
    if d and not (work / 'transform.npz').exists():
        build(0)
    if path.is_file() and (segments / f'seg_{d}.npy').exists() and (work / 'transform.npz').exists():
        return
    start = time.monotonic()
    f = raw(d)
    n = sizes(f.search_id)
    y = f.target.to_numpy(dtype='i2') if d < 5 else np.zeros(len(f), dtype='i2')
    a = pd.read_parquet(source / f'features_{d}.parquet', columns=core)
    seg = views(d, a, n)
    np.save(segments / f'seg_{d}.npy', seg)
    gc.collect()
    b = pd.read_parquet(source / f'peers_{d}.parquet', columns=more)
    values = np.column_stack((a.to_numpy(dtype='f'), b.to_numpy(dtype='f')))
    assert len(values) == sum(n)
    if d == 0:
        ref = values[::5].copy()
        scale = np.nanmax(abs(ref), axis=0) > 10.0
        ref[:, scale] = np.arcsinh(ref[:, scale])
        mu = np.nan_to_num(np.nanmean(ref, axis=0))
        sigma = np.nan_to_num(np.nanstd(ref, axis=0), nan=1.0).clip(0.05)
        np.savez(work / 'transform.npz', mu=mu, sigma=sigma, scale=scale)
    info = np.load(work / 'transform.npz')
    cat = values[:, 0].astype('i2')
    p = values[:, core.index('prob_z')].copy()
    scale = info['scale']
    values[:, scale] = np.arcsinh(values[:, scale])
    values -= info['mu']
    values /= info['sigma']
    np.nan_to_num(values, copy=False)
    np.clip(values, -4.0, 4.0, out=values)
    np.savez(path, x=values[:, 1:].astype('f2'), p=np.nan_to_num(p).clip(-3, 3), c=cat, n=n, y=y, seg=seg)
    print('prepped', d, values.shape, seg.max(axis=0), round(time.monotonic() - start, 1), flush=True)

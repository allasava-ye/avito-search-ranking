import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa

from final_rank.foundation.common import standard
from metric import sizes
from prepare import cache

folder = cache / 'fifth/regime'
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
features = {
    'x_{}': 'price age category cost_rank cost_med cost_z cost_std fresh_rank fresh_z fresh_3 fresh_7 '
    'size txt_qlen txt_qwords txt_tlen txt_count txt_num_cover txt_num_conflict txt_tri '
    'txt_tri_rank txt_code_cover txt_precision txt_cover txt_look txt_root txt_translit '
    'txt_tnum txt_fuzzy txt_unit_cover txt_new txt_orig txt_latin txt_caps txt_punct '
    'txt_exact txt_first user_views_7d user_item_views_7d user_logcat_views_7d '
    'user_item_hours_since_view user_logcat_view_share_7d user_logcat_hours_since_view '
    'price_vs_user_logcat_median_7d hist_close hist_rank hist_seen hist_count',
    'v2/text/{}': 'w_precision w_gap w_rare w_num_extra w_soft_min w_phrase w_accessory w_condition w_used '
    'w_defect w_authenticity w_audience w_num_dist w_model w_first',
    'v2/group/{}': 'g_batch_gap g_round g_duplicate g_density g_age_density g_budget_rank g_budget_delta g_last_item g_revisit',
    'v2/cross/{}': 'cross',
    'semantic_{}': 'sem_cos',
    'v2/exposure/{}': 'exp_local_count exp_item_count exp_profile_count exp_item_minutes exp_item_overlap exp_profile_overlap',
}


def data(day):
    raw = pd.read_parquet(cache / f'day_{day}.parquet', columns=['search_id', 'pctr'])
    n = sizes(raw.search_id)
    y = standard(raw.pctr, n).clip(-3.5, 3.5).astype('f')
    total = sum(len(fields.split()) for fields in features.values()) + 6
    matrix = np.empty((n.sum(), total), dtype='f')
    i = 0
    for pattern, fields in features.items():
        frame = pd.read_parquet(cache / (pattern.format(day) + '.parquet'), columns=fields.split())
        for col in fields.split():
            value = frame[col].to_numpy(dtype='f')
            if col in ['price', 'age']:
                value = np.log1p(value)
            matrix[:, i] = value
            i += 1
            if col in ['cross', 'sem_cos', 'w_precision', 'txt_tlen', 'g_density', 'txt_tri']:
                matrix[:, i] = standard(value, n).clip(-3.5, 3.5)
                i += 1
    assert i == total
    return matrix, y, n


def train():
    x, y, _ = data(0)
    params = dict(
        objective='regression',
        num_leaves=21,
        min_data_in_leaf=360,
        learning_rate=0.082,
        max_bin=47,
        num_threads=2,
        force_col_wise=True,
        verbosity=-1,
        seed=476,
        bagging_fraction=0.85,
        bagging_freq=1,
        feature_fraction=0.69,
        lambda_l2=14,
    )
    return lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=123)


def calibrate(day, model):
    x, _, n = data(day)
    pred = model.predict(x, num_threads=2)
    pred -= np.repeat(np.add.reduceat(pred, n.cumsum() - n) / n, n)
    if day < 5:
        train = pd.read_parquet(cache / f'day_{day}.parquet', columns=['search_id', 'target'])
        active = train.groupby('search_id', sort=False).target.transform('max').to_numpy() > 0
        pred = pred[active]
    return pred.astype('f')


def build():
    folder.mkdir(exist_ok=True, parents=True)
    model = train()
    for day in [2, 3, 4, 8]:
        blocks = [day] if day < 5 else range(8, 13)
        score = np.concatenate([calibrate(k, model) for k in blocks])
        np.save(folder / f'old_{day}.npy', score)


if __name__ == '__main__':
    build()

import gc
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from groupdata import build, folder, source, work

from metric import ideal

features = (
    'category user_logcat_views_7d user_item_hours_since_view price_vs_user_logcat_median_7d price age '
    'prob_rank prob_gap prob_std cost_rank fresh_rank hist_close hist_rank txt_tlen txt_tri txt_cover txt_count '
    'txt_fuzzy txt_fuzzy_min txt_code_cover size txt_unit_cover txt_qnum txt_qwords prob_mean prob_ties '
    'user_views_7d txt_precision txt_jac txt_order txt_prefix txt_price_diff w_num_extra w_soft_min w_phrase '
    'w_precision w_condition w_authenticity w_model exp_item_count exp_local_minutes exp_item_minutes '
    'exp_profile_overlap g_budget_rank g_budget_delta g_last_item g_age_density g_round g_p_cost g_p_age '
    'g_p_budget g_familiar g_revisit nb_peer_p nb_pressure nb_cluster nb_popular_shape nb_popular_price '
    'nb_seen_product nb_peer_budget nb_seen_strength nb_weighted_query path_steps path_numeric path_cost '
    'path_history path_prior path_seen var_dominated var_part var_pack inn_prior inn_count inn_delta inn_local '
    'inn_drift inn_exact inn_shock time_repeat competition cost_tail seq_all_cohort'
).split()
groupcols = (
    'prob_z pctr seq_logit price_logit cost_z fresh_z past_relative history_delta nb_pressure_std '
    'path_missing_std txt_tri_std txt_tlen_std cross_std sem_cos_std w_precision_std age_std price_std '
    'user_item_views_7d g_price_gap g_fresher g_dominated g_density exp_local_count exp_local_overlap txt_exact '
    'w_used w_defect w_accessory w_rare time_low time_new txt_num_cover txt_num_conflict cost_integer vol_price '
    'vol_age vol_vocab cross sem_cos'
).split()


features += [col for col in groupcols if col not in features]


def summed(z, k):
    return np.bincount(k, weights=z)


def norm(z, k):
    return z - np.log(summed(np.exp(z), k))[k]


class slate:
    def __init__(self, d):
        build(d)
        info = np.load(work / f'data{d}.npz')
        self.n, self.y, self.seg = info['n'], info['y'], info['seg']
        self.s = self.n.cumsum() - self.n
        self.k = 1 + np.maximum.reduceat(self.seg, self.s, axis=0)
        self.g = np.repeat(np.arange(len(self.n)), self.n)
        self.idcg = ideal(self.y, self.n).clip(1)
        self.u = self.y / self.idcg[self.g]
        self.b = self.seg + (self.k.cumsum().reshape(self.k.shape) - self.k)[self.g]
        self.groups = np.repeat(np.arange(self.k.size), self.k.ravel())
        frame = pd.read_parquet(source / f'features_{d}.parquet', columns=features)
        z = frame.fillna(0.0)
        self.prior = (
            0.57 * z.seq_logit.clip(-2, 2)
            + 0.125 * z.prob_z
            + 0.06 * z.cross_std
            + 0.065 * z.sem_cos_std
            - 0.05 * z.fresh_z
            + 0.07 * z.txt_tri_std
            + 0.19 * z.history_delta
            - 0.20 * np.log1p(z.exp_local_count)
        ).to_numpy(dtype='d')
        self.raw = frame.to_numpy(dtype='f')
        self.context = z[groupcols].to_numpy(dtype='f', copy=True)
        self.context[:, groupcols.index('user_item_views_7d')] = np.log1p(
            self.context[:, groupcols.index('user_item_views_7d')]
        )
        self.mass = np.log(summed(np.repeat(np.exp(self.prior), 3), self.b.ravel()))
        self.u_group = summed(np.repeat(self.u, 3), self.b.ravel())

    def aggregate(self):
        order = np.argsort(self.b.ravel(), kind='stable')
        counts = np.bincount(self.b.ravel())
        first = counts.cumsum() - counts
        prior = self.prior[order // 3]
        group = self.groups
        common = np.column_stack(
            [
                counts,
                np.log(counts),
                self.mass,
                self.mass - np.log(counts),
                group % 3,
                self.n[group // 3],
                self.k.ravel()[group],
                counts / self.n[group // 3],
            ]
        )
        weight = np.exp(prior - self.mass[self.b.ravel()[order]])[:, None].astype('f')
        x = self.context[order // 3]
        mu = np.add.reduceat(x, first, axis=0) / counts[:, None].astype('f')
        best = np.maximum.reduceat(x[:, :18], first, axis=0)
        worst = np.minimum.reduceat(x[:, :18], first, axis=0)
        intent = np.add.reduceat(x * weight, first, axis=0)
        return np.column_stack([common, mu, best, worst, intent]).astype('f')

    def collapse(self, base, group):
        total = np.log(summed(np.repeat(np.exp(base), 3), self.b.ravel()))
        correction = norm(group, self.groups) - norm(total, self.groups)
        return correction[self.b]


def train(ds, level, seed):
    if level == 'group':
        x = ds.aggregate()
        target = ds.u_group
        prior = ds.mass
        sizes = ds.k.ravel()
    else:
        x = ds.raw
        target = ds.u
        prior = ds.prior
        sizes = ds.n
    gid = np.repeat(np.arange(len(sizes)), sizes)
    total = summed(target, gid)[gid]

    def objective(pred, dataset):
        p = np.exp(norm(pred + prior, gid))
        return p * total - target, (p * (1 - p) * total).clip(0.001)

    settings = dict(
        objective=objective,
        metric='None',
        verbosity=-1,
        num_leaves=13,
        learning_rate=0.087,
        max_bin=39,
        bin_construct_sample_cnt=17000,
        num_threads=1,
        min_data_in_leaf=205,
        lambda_l2=10.0,
        feature_fraction=0.61,
        min_sum_hessian_in_leaf=6.0,
        seed=seed,
        force_col_wise=True,
    )
    data = lgb.Dataset(x, label=target)
    return lgb.train(settings, data, num_boost_round=62 if level == 'row' else 41)


bank = {}


def process(day):
    start = time.monotonic()
    models = []
    for k in range(min(day - 1, 5)):
        if k not in bank:
            a = slate(k)
            row = train(a, 'row', 187 + k)
            gc.collect()
            mass = train(a, 'group', 443 + k)
            bank[k] = (row, mass)
            del a
            gc.collect()
            print('trained', k, round(time.monotonic() - start, 1), flush=True)
        models.append(bank[k])
    output = []
    for d in [day] if day < 5 else range(8, 13):
        ds = slate(d)
        x = ds.aggregate()
        row = ds.prior + np.mean([m.predict(ds.raw, num_threads=1) for m, _ in models], axis=0)
        group = ds.mass + np.mean([m.predict(x, num_threads=1) for _, m in models], axis=0)
        delta = ds.collapse(row, group)
        output.append((row + 0.45 * delta.mean(1)).astype('f'))
        del ds, x
        gc.collect()
    role = np.load(folder / f'role_{day}.npy').astype('d')
    smooth = np.concatenate(output).astype('d')
    np.save(folder / f'half_{day}.npy', (role + smooth) / 2)
    print('groups', day, round(time.monotonic() - start, 1), flush=True)


if __name__ == '__main__':
    for day in map(int, sys.argv[1:]):
        process(day)
        gc.collect()

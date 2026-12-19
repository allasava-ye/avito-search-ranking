import copy
import gc
import sys
from time import monotonic

import numpy as np
import pandas as pd
import torch
from common9 import Data, days, groups, norm, partition, prior, raw, root, train_days
from peers6 import projection
from torch import nn

from metric import ideal, sizes
from ranking.network import convert, total

torch.set_num_threads(1)
if torch.get_num_interop_threads() > 1:
    torch.set_num_interop_threads(1)


def text(k):
    with np.load(prior / f'text_{k}.npz') as u:
        mean, ax, scale = projection()
        basis = ax[:, :64] * scale[None, :64]
        t = (u['t'].astype('f') - mean) @ basis
        q = u['q'].astype('f') @ basis
        with np.load(prior / 'text_0.npz') as first:
            q -= first['q'].astype('f').mean(0) @ basis

        def unit(v):
            return v / np.sqrt((v * v).mean(1, keepdims=True)).clip(0.0001)

        return unit(t)[u['ix']], unit(q)


def pack(k, stats, train=False):
    x = pd.read_parquet(
        prior / f'features_{k}.parquet',
        columns=(
            'category pctr price age user_item_views_7d user_item_hours_since_view user_logcat_views_7d '
            'user_logcat_hours_since_view price_vs_user_logcat_median_7d prob_rank prob_z prob_gap prob_std '
            'cost_z fresh_z hist_close txt_tri txt_fuzzy txt_num_cover txt_num_conflict txt_caps txt_match_p '
            'txt_qwords txt_count txt_tlen txt_twords w_precision w_rare w_accessory w_condition w_num_extra '
            'sem_cos cross cross_std sem_cos_std txt_tri_std past_relative aff_band aff_fresh var_dominated '
            'var_part time_low time_repeat time_new vol_price vol_vocab vol_age price_logit path_missing '
            'path_cost path_history path_prior history_delta nb_pressure nb_peer_p nb_popular_shape '
            'nb_peer_budget nb_seen_product g_budget_delta g_age_density g_fresher g_last_item g_dominated '
            'inn_prior inn_count inn_delta seq_logit'
        ).split(),
    )
    tags = pd.read_parquet(
        prior / f'tags_{k}.parquet',
        columns='matched clash number_exact size_miss year_miss code_miss seen_yes seen_no prior_yes prior_no'.split(),
    ).add_prefix('tag_')
    peers = pd.read_parquet(
        prior / f'peers_{k}.parquet',
        columns=(
            'premium rel_sim_delta alt_match quality rivals rel_view density_p graph_age graph_price graph_prob '
            'graph_cheap close_cheap'
        ).split(),
    ).add_prefix('peer_')
    a = raw(k, 'query')
    n = sizes(a.search_id)
    g = np.repeat(np.arange(len(n), dtype='i4'), n)
    c = groups(g, partition(k)[:, 0])
    count = np.bincount(c)
    z = 0.5 * norm(np.load(prior / f'proxy_{k}.npy'), n) if k < 2 else np.zeros(len(a))
    y = np.zeros(len(a))
    if train:
        if k >= 2:
            z = 0.5 * Data(k).z
        label = a.target.to_numpy(dtype='f')
        y = label / ideal(label, n)[g]
    q = x.prob_z.fillna(0.0).to_numpy()
    prior_score = (
        0.56 * q
        + 0.15 * norm(x.cross, n)
        + 0.1 * norm(x.sem_cos, n)
        + 0.08 * norm(x.txt_tri, n)
        - 0.12 * norm(x.cost_z, n)
        - 0.08 * norm(x.fresh_z, n)
        + 0.18 * norm(x.user_item_views_7d, n)
    )
    frame = pd.concat([x, tags, peers], axis=1)
    frame['candidate_count'] = count[c]
    names = (
        'prob_z cost_z fresh_z txt_tri_std cross_std sem_cos_std past_relative w_precision nb_peer_p time_new '
        'g_fresher txt_tlen price_logit user_item_views_7d path_missing seq_logit tag_matched tag_clash'
    ).split()
    v = frame[names].fillna(0.0).to_numpy(dtype='f')
    order = np.argsort(c, kind='stable')
    lengths = count[count > 0].astype('i8')
    index = lengths.cumsum() - lengths
    center = np.add.reduceat(v[order], index, axis=0) / lengths[:, None]
    target = np.empty_like(v)
    target[order] = v[order] - np.repeat(center, lengths, axis=0)
    frame = pd.concat([frame, pd.DataFrame(target, columns=names).add_prefix('diff_')], axis=1)
    xx, category = convert(frame, stats)
    t, qv = text(k)
    title = t[order]
    query = qv[g[order[index]]]
    yy = np.column_stack([y, z, prior_score, np.zeros(len(a))]).astype('f')[order]
    if train:
        yy[:, 3] = a.target.to_numpy()[order] == 3
    return dict(
        x=xx[order],
        category=category[order],
        title=torch.from_numpy(title),
        y=torch.from_numpy(yy),
        query=torch.from_numpy(query),
        length=lengths,
        order=order,
    )


def iterate(data, rng=None):
    n = data['length']
    y = data['y']
    starts = n.cumsum() - n
    if rng is None:
        order = np.arange(len(n))
    else:
        mask = (np.add.reduceat(y[:, 0].numpy(), starts) > 0) & (n > 1)
        order = rng.permutation(np.flatnonzero(mask))
    for k in range(0, len(order), 288):
        pick = order[k : k + 288]
        num = n[pick]
        grp = np.repeat(np.arange(len(pick)), num)
        rows = (starts[pick] - num.cumsum() + num)[grp] + np.arange(len(grp))
        inp = (
            data['x'][rows],
            data['category'][rows],
            data['title'][rows],
            data['query'][pick],
            torch.from_numpy(grp),
            torch.from_numpy(num),
        )
        yield inp, y[rows]


class Choice(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.cat = nn.Embedding(512, 6)
        self.doc = nn.Sequential(nn.Dropout(0.25), nn.Linear(64, 20, bias=False), nn.LayerNorm(20))
        self.search = nn.Sequential(nn.Dropout(0.25), nn.Linear(64, 20, bias=False), nn.LayerNorm(20))
        self.row = nn.Sequential(nn.Linear(width + 6, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.2))
        self.context = nn.Sequential(nn.Linear(128, 32), nn.SiLU(), nn.Linear(32, 64))
        self.judge = nn.Sequential(nn.Linear(64 + 40, 48), nn.SiLU(), nn.Dropout(0.25), nn.Linear(48, 4))

    def forward(self, x, category, title, query, g, n):
        v = self.row(torch.cat([x, self.cat(category)], 1))
        mu = total(v, g, n) / n[:, None]
        h = v - mu[g]
        sigma = total(h * h, g, n) / n[:, None]
        ctx = self.context(torch.cat([mu, sigma], 1)).tanh()
        t = self.doc(title)
        z = t - (total(t, g, n) / n[:, None])[g]
        match = self.search(query)[g] * z
        return self.judge(torch.cat([h * (1.0 + ctx[g]), z, match], 1)).clip(-6, 6)


def error(model, inp, y):
    g, n = inp[-2:]
    v = model(*inp)
    prior = y[:, 1:2]
    base = y[:, 2:3]
    logits = v + torch.cat([base, prior, prior, base], 1)
    lp = logits - total(logits.exp(), g, n).log()[g]
    u = y[:, :1]
    teacher = u / (total(u, g, n)[g].clip(0.01))
    target = torch.cat([u, u, teacher * (1.0 + y[:, 3:4] * 0.35), teacher], 1)
    loss = -(lp * target).sum(0) / len(n)
    return 0.35 * loss[0] + 0.28 * loss[1] + 0.17 * loss[2] + 0.2 * loss[3]


def fit(data, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Choice(data[0]['x'].shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.03)
    for epoch in range(7):
        model.train()
        streams = [iterate(a, rng) for a in data]
        while streams:
            i = int(rng.integers(len(streams)))
            try:
                inp, y = next(streams[i])
            except StopIteration:
                streams.pop(i)
                continue
            opt.zero_grad(set_to_none=True)
            loss = error(model, inp, y)
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if epoch == 3:
            opt.param_groups[0]['lr'] = 0.0017
        if epoch in [1, 3, 6]:
            yield model.eval(), epoch + 1


@torch.no_grad()
def infer(model, test):
    vals = []
    for inp, y in iterate(test):
        a = model(*inp)
        a[:, 0] += y[:, 2]
        a[:, 3] += y[:, 2]
        vals.append(a.numpy())
    a = np.concatenate(vals)
    b = np.empty_like(a)
    b[test['order']] = a
    return b


def run(d):
    t = monotonic()
    stats = {}
    data = [pack(k, stats, True) for k in train_days(d)]
    test = pack(d, stats) if d < 5 else None
    print('loaded', d, round(monotonic() - t, 1), flush=True)
    nets = []
    for seed in [1423, 223, 450]:
        for model, e in fit(data, seed):
            nets.append((copy.deepcopy(model), e))
        print(d, seed, round(monotonic() - t, 1), flush=True)
    del data
    gc.collect()
    agg = {}
    for k in days(d):
        a = test if test is not None else pack(k, stats)
        out = {}
        for model, e in nets:
            b = infer(model, a)
            out[e] = out.get(e, 0) + b / 3.0
        for e, v in out.items():
            agg.setdefault(str(e), []).append(v)
        del a
        gc.collect()
    np.savez(root / f'contrast_{d}.npz', **{e: np.concatenate(v) for e, v in agg.items()})
    print('saved', d, round(monotonic() - t, 1), flush=True)


if __name__ == '__main__':
    for d in map(int, sys.argv[1:]):
        run(d)

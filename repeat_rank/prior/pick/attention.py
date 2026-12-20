import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from torch import nn

from final_rank.foundation.common import active, standard
from metric import ideal, sizes
from ranking.network import convert
from finish.choice import batches

folder = Path('.cache/sixth/nets')
folder.mkdir(exist_ok=True, parents=True)
root = Path('.cache/step6')

columns = (
    'category price age user_item_views_7d user_logcat_views_7d user_item_hours_since_view '
    'user_logcat_hours_since_view price_vs_user_logcat_median_7d cost_rank fresh_rank hist_close hist_rank '
    'txt_tlen txt_tri txt_cover txt_num_cover txt_num_conflict txt_fuzzy txt_count txt_exact txt_tnum '
    'txt_twords txt_code_cover size txt_compact txt_unit_cover txt_qnum txt_qlen txt_qwords txt_new '
    'cost_z fresh_z cost_std hist_count user_views_7d txt_precision txt_jac txt_order txt_masked txt_caps '
    'txt_punct txt_price_diff txt_latin txt_match_p sem_cos cross w_rare w_num_extra w_soft_min w_phrase '
    'w_used w_defect w_precision w_accessory w_condition w_authenticity w_gap w_model w_partial w_num_dist '
    'exp_local_count exp_local_overlap exp_item_count exp_item_minutes exp_profile_overlap g_budget_rank '
    'g_budget_delta g_last_item g_density g_age_density g_dominated g_round g_familiar g_revisit g_price_gap '
    'g_fresher nb_popular_shape nb_peer_budget nb_seen_product nb_seen_strength nb_weighted_query path_steps '
    'path_missing path_numeric path_cost path_history path_prior path_seen path_promoted path_recurring path_overlap '
    'history_delta aff_band aff_fresh aff_budget_gap aff_rank_gap aff_tilt var_part var_pack var_template '
    'var_discount var_margin var_dominated var_role_cost var_unit_cost var_variants cross_std sem_cos_std '
    'txt_tri_std w_precision_std age_std price_std path_missing_std txt_tlen_std time_new time_repeat '
    'match_price past_relative seen_candidate interest repeat_rel cost_integer similar_price above log_words'
).split()

peers = (
    'sim_delta quality graph_age graph_price graph_view graph_cheap close_cheap close_logprice '
    'closest premium diff_qual density_cross rel_view alt_match other_price rivals '
    'rivals_ok recall_qual recall_last rel_sim_delta rel_close_logprice rel_closest rel_graph_rare'
).split()

tags = 'matched clash total number_exact size_miss year_miss code_miss seen_yes seen_no prior_yes prior_no'.split()
trace = 'linked pause repeats prev_interest hidden text_bias price_bias win_title win_price win_joint cover_shift terms_shift top_seen opposite prior_visit'.split()


def read(day, stats):
    raw = pd.read_parquet(root / f'features_{day}.parquet', columns=columns + ['prob_rank', 'pctr'])
    frame = active(day)
    n = sizes(frame.search_id).astype('i8')
    parts = [raw[columns]]
    for prefix, cols in [('peers', peers), ('tags', tags), ('paths/trace', trace)]:
        block = pd.read_parquet(root / f'{prefix}_{day}.parquet', columns=cols)
        parts.append(block.add_prefix(prefix + '_'))
    x, c = convert(pd.concat(parts, axis=1), stats)
    g = np.repeat(np.arange(len(n)), n)
    assert len(x) == n.sum()
    z = standard(raw.pctr, n).clip(-3.2, 3.2)
    a = np.column_stack([z, standard(raw.prob_rank, n), standard(raw.price_std, n), standard(raw.age_std, n),
                         standard(raw.cross, n), standard(raw.txt_tri, n), standard(raw.sem_cos, n),
                         standard(raw.past_relative, n), standard(raw.user_item_views_7d.fillna(0), n)]).clip(-3.2, 3.2)
    y = np.zeros((len(x), 2), dtype='f')
    if day < 5:
        labels = frame.target.to_numpy(dtype='f')
        y[:, 0] = labels / ideal(labels, n)[g]
        y[:, 1] = labels > 0
    return x, c, torch.tensor(a, dtype=torch.float32), torch.from_numpy(y), n


class View(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.row = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(.23))
        self.cat = nn.Embedding(512, 8)
        self.pool = nn.Linear(64, 16)
        self.scale = nn.Sequential(nn.Linear(40, 48), nn.SiLU(), nn.Linear(48, 64), nn.Tanh())
        self.keys = nn.Linear(64, 48)
        self.price = nn.Parameter(torch.tensor([.65, .05]))
        self.match = nn.Parameter(torch.tensor([.05, .6]))
        self.bias = nn.Sequential(nn.Linear(80, 48), nn.SiLU(), nn.Dropout(.18), nn.Linear(48, 5))
        self.cal = nn.Sequential(nn.Linear(84, 24), nn.SiLU(), nn.Linear(24, 2))

    def forward(self, x, cat, a, mask):
        v = self.row(x)
        keep = mask[:, :, None]
        n = keep.sum(1)
        p = self.pool(v)
        center = (p * keep).sum(1) / n
        spread = (((p - center[:, None]).square() * keep).sum(1) / n + 1.e-5).sqrt()
        global_x = torch.cat((self.cat(cat), center, spread), 1)
        v = v * (1 + self.scale(global_x)[:, None])
        q, k, val = self.keys(v).reshape(*x.shape[:2], 2, 24).permute(0, 2, 1, 3).chunk(3, 3)
        cost, fresh, cross, lex, sem, budget, seen = a[:, :, 2:].unbind(-1)
        exact = .46 * cross + .34 * lex + .2 * sem

        def dist(t):
            return (t[:, :, None] - t[:, None]).abs()[:, None]

        sim = q @ k.transpose(-2, -1) * .32
        sim = sim - dist(cost) * self.price[:, None, None] - dist(exact) * self.match[:, None, None]
        weights = sim.masked_fill(~mask[:, None, None, :], -1.e3).softmax(-1)
        context = (val - weights @ val).transpose(1, 2).reshape(*x.shape[:2], 16)
        h = torch.cat([v, context], 2)
        direct, click, proxy, temp, prior = self.bias(h).unbind(2)
        proxy = proxy + .15 * exact - .08 * fresh - .07 * cost
        p, r = a[:, :, :2].unbind(2)
        clean = .8 * p + .2 * r
        if self.training:
            noise = .8 * torch.rand_like(clean[:, :1]).square()
            clean = clean * (1 - noise.square()).sqrt() + noise * torch.randn_like(clean)
        u = clean - proxy.detach()
        support = torch.stack([u, u.abs(), clean, clean.abs()], 2)
        gain, tail = self.cal(torch.cat([h, support], 2)).unbind(-1)
        scale = .42 + .37 * temp.tanh()
        anchor = .15 * exact + .07 * budget + .11 * seen - .08 * fresh
        price = anchor + direct + .3 * prior
        full = price + scale * u + .55 * gain
        alt = click + scale * clean + .4 * tail
        out = .82 * full + .18 * alt
        return out, price, proxy, alt, scale, clean


def loss(outputs, a, y, mask):
    out, prior, proxy, alt, scale, clean = outputs
    u, events = y.unbind(2)

    def ce(logit, gains):
        logp = logit.masked_fill(~mask, -1.e3).log_softmax(1)
        return -(logp * gains).sum(1)

    g = events / events.sum(1, keepdim=True).clamp(min=1)
    pred = ((proxy - a[:, :, 0]).square() * mask).sum(1) / mask.sum(1)
    return (ce(out, u) + .23 * ce(alt, g) + .35 * ce(prior, u) + .95 * pred).mean()


@torch.no_grad()
def predict(net, data):
    net.eval()
    pred = torch.empty((len(data[0]), 5))
    for idx, x, c, a, mask, _ in batches(data):
        z = net(x, c, a, mask)
        pred[idx[mask]] = torch.stack(z[:5], 2)[mask]
    return pred.numpy()


def fit(train, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = View(train[0][0].shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=.0038, weight_decay=.055)
    snapshots = []
    for epoch in range(1, 7):
        net.train()
        streams = [iter(batches(ds, rng)) for ds in train]
        opt.param_groups[0]['lr'] = .0038 * max(.28, 1 - (epoch - 1) * .14)
        while streams:
            i = rng.integers(len(streams))
            try:
                _, x, c, a, mask, y = next(streams[i])
            except StopIteration:
                streams.pop(i)
                continue
            opt.zero_grad(set_to_none=True)
            z = loss(net(x, c, a, mask), a, y * mask[:, :, None], mask)
            z.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        if epoch in (2, 4, 6):
            snapshots.append({k: w.clone() for k, w in net.state_dict().items()})
    return net, snapshots


def ensemble(day, count):
    stats = {}
    train = [read(i, stats) for i in range(min(5, day - 1))]
    held = read(day, stats) if day < 5 else None
    acc = []
    for j in range(count):
        seed = 7625 + j * 144
        net, snapshots = fit(train, seed)
        values = []
        for d in [day] if day < 5 else range(8, 13):
            test = held if held is not None else read(d, stats)
            part = []
            for state in snapshots:
                net.load_state_dict(state)
                part.append(predict(net, test))
            values.append(np.mean(part, 0))
            del test
        scores = np.concatenate(values)
        assert np.isfinite(scores).all()
        acc.append(scores)
        print('день', day, 'модель', j + 1, flush=True)
    np.save(folder / f'view_{count}_{day}.npy', np.mean(acc, 0))


if __name__ == '__main__':
    for d in map(int, sys.argv[2:]):
        ensemble(d, int(sys.argv[1]))
        gc.collect()

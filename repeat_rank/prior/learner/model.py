import gc
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from torch import nn
from torch.nn import functional as fn

from final_rank.foundation.common import active, rank, standard
from metric import ideal, sizes
from prepare import cache

folder = cache / 'eighth/learner'
folder.mkdir(exist_ok=True, parents=True)
source = cache / 'step6'
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
torch.set_num_threads(2)
torch.set_num_interop_threads(1)

columns = (
    'category pctr price age user_item_views_7d user_logcat_views_7d user_logcat_hours_since_view '
    'price_vs_user_logcat_median_7d prob_rank prob_z prob_std cost_rank fresh_rank hist_close '
    'txt_tlen txt_tri txt_cover txt_num_cover txt_num_conflict txt_fuzzy txt_count txt_exact txt_tnum '
    'txt_code_cover size txt_compact txt_unit_cover txt_qnum txt_qlen txt_qwords txt_new cost_z fresh_z '
    'prob_mean cost_std hist_count user_views_7d txt_precision txt_jac txt_order txt_masked txt_caps '
    'txt_punct txt_price_diff txt_latin sem_cos cross w_rare w_num_extra w_soft_min w_phrase w_used '
    'w_defect w_precision w_accessory w_condition w_authenticity w_gap w_model w_partial w_num_dist '
    'exp_local_count exp_local_overlap exp_item_count g_budget_rank g_budget_delta g_density g_age_density '
    'g_dominated g_round g_p_cost g_p_age g_p_budget g_revisit g_price_gap g_fresher nb_pressure '
    'nb_cluster nb_popular_shape nb_peer_budget nb_seen_product path_steps path_missing path_cost '
    'path_recurring path_overlap aff_rank_gap aff_tilt var_pack var_template var_discount var_margin '
    'inn_prior inn_count inn_delta inn_lift inn_flips seq_logit cross_std txt_tri_std vol_price '
    'price_logit past_relative seen_candidate interest competition similar_price above log_words'
).split()

def read(day, prior=None):
    raw = pd.read_parquet(source / f'features_{day}.parquet', columns=columns)
    extras = []
    for name, keys in [
        ('peers', 'quality graph_price graph_prob graph_view graph_cheap close_cheap close_logprice closest premium diff_qual rivals rivals_ok recall_qual rel_sim_delta rel_close_logprice'),
        ('tags', 'matched clash total number_exact size_miss year_miss code_miss seen_yes seen_no prior_yes prior_no'),
        ('paths/trace', 'linked pause repeats prior_score prev_interest previous_p delta_p hidden text_bias price_bias win_title win_price win_joint cover_shift terms_shift expected_p centered_p top_p top_seen opposite prior_visit old_bid')
    ]:
        extras.append(pd.read_parquet(source / f'{name}_{day}.parquet', columns=keys.split()))
    data = active(day)
    n = sizes(data.search_id)
    s = np.cumsum(n) - n
    g = np.repeat(np.arange(len(n)), n)
    if prior is None:
        prior = np.load(source / f'proxy_{day}.npy' if day < 2 else cache / f'step5/new_{day}.npy')
    pos = rank(prior, n)

    def norm(a):
        return standard(a, n).clip(-3, 3)

    x = pd.concat([raw, *extras], axis=1)
    matrix = np.empty((len(x), len(x.columns) - 1), dtype='f')
    for j, k in enumerate(x.columns[1:]):
        matrix[:, j] = norm(np.arcsinh(x[k].to_numpy(dtype='f')))
    rel = .4 * norm(raw.cross) + .3 * norm(raw.sem_cos) + .3 * norm(raw.txt_tri)
    popularity = norm(raw.pctr)
    level = np.array([norm(prior), popularity, rel, -norm(np.log1p(raw.price)),
                      -norm(np.log1p(raw.age)), norm(raw.past_relative), norm(raw.user_item_views_7d),
                      -np.log(pos / 10).clip(-2, 2)], dtype='f').T.copy()
    ctx = np.column_stack([raw.category, raw.prob_mean, raw.prob_std, raw.cost_std,
                           raw.txt_qwords, raw.txt_qnum, raw.user_views_7d, raw.user_logcat_views_7d,
                           raw.path_steps, raw.txt_tri_std, raw.cross_std, raw['size']])
    ctx = np.nan_to_num(np.arcsinh(ctx[s].astype('f')))
    ctx[:, 0] = raw.category.to_numpy()[s]
    ctx[:, 1:3] *= 10
    target = np.zeros((len(data), 3), dtype='f')
    target[:, 2] = pos
    if day < 5:
        y = data.target.to_numpy()
        target[:, 0] = y / ideal(y, n)[g]
        target[:, 1] = y > 0
    return tuple(map(torch.from_numpy, [matrix, level, target, ctx])), n

def batches(ds, rng=None):
    (x, a, y, c), n = ds
    starts = n.cumsum() - n
    order = np.argsort(n + (rng.uniform(-1., 1., len(n)) if rng is not None else 0))
    slices = [order[i:i + 192] for i in range(0, len(n), 192)]
    if rng is not None:
        rng.shuffle(slices)
    for ids in slices:
        width = n[ids]
        loc = np.arange(width.max())[None, :]
        mask = loc < width[:, None]
        ix = torch.from_numpy(starts[ids, None] + np.minimum(loc, width[:, None] - 1))
        yield ix, x[ix], a[ix], c[ids], torch.from_numpy(mask), y[ix]

class Scout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.cat = nn.Embedding(512, 8)
        self.encode = nn.Sequential(nn.Linear(width, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(.25))
        self.pool = nn.Linear(48, 12)
        self.gate = nn.Sequential(nn.Linear(55, 48), nn.SiLU(), nn.Dropout(.2), nn.Linear(48, 48))
        self.main = nn.Sequential(nn.Linear(55, 40), nn.SiLU(), nn.Dropout(.18), nn.Linear(40, 4))
        self.tail = nn.Sequential(nn.Linear(67, 40), nn.SiLU(), nn.Dropout(.2), nn.Linear(40, 3))

    def forward(self, x, a, c, mask):
        row = self.encode(x)
        p = self.pool(row)
        def mean(m):
            return (p * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        full = mean(mask)
        outside = mean((a[:, :, -1] < -.7) & mask)
        inside = mean((a[:, :, -1] >= 0) & (a[:, :, -1] < .6) & mask)
        context = torch.cat((self.cat(c[:, 0].long()), c[:, 1:], full, inside - full, outside - full), 1)
        encoded = row * (1 + self.gate(context).tanh()[:, None])
        v = torch.cat((encoded, a[:, :, 1:]), -1)
        plain, aux, single, conditional = self.main(v).unbind(-1)
        extreme, drop, rare = self.tail(torch.cat((v, p - inside[:, None]), -1)).unbind(-1)
        base, ctr, text, cost, age, budget, seen, _ = a.unbind(-1)
        prior = .43 * ctr + .22 * text + .08 * cost + .05 * age + .05 * budget + .12 * seen
        return (prior + plain, aux, single + prior, conditional + prior,
                .45 * base + extreme, .45 * base + drop, .3 * base + rare)

def loss(values, y, mask):
    utility, target, pos = y.unbind(-1)
    utility = utility * mask
    target = target * mask
    deep = mask & (pos >= 18)
    edge = mask & (pos >= 5) & (pos < 13)
    action = target.sum(1, keepdim=True)
    solo = action == 1
    hidden = (target * deep).sum(1, keepdim=True) == action
    def ce(value, keep, label, factor=1.):
        x = value.masked_fill(~keep, -1.e3)
        return (-x.log_softmax(1) * keep * label * factor).sum(1)
    plain, aux, single, conditional, extreme, drop, rare = values
    main = ce(plain, mask, utility)
    regression = (fn.smooth_l1_loss(aux, -torch.log(pos / 10).clip(-2, 2), reduction='none') * mask).sum(1) / mask.sum(1)
    return (main + .5 * regression + .4 * ce(single, mask, target, .1 + solo) +
            .45 * ce(conditional, deep, utility, 1 + hidden) +
            .7 * ce(extreme, deep | edge, utility) + .6 * ce(drop, edge, utility) +
            .6 * ce(rare, deep | edge, utility, .2 + solo)).mean()

def fit(train, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Scout(train[0][0][0].shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.07)
    saved = []
    for epoch in range(5):
        net.train()
        streams = [iter(batches(ds, rng)) for ds in train]
        opt.param_groups[0]['lr'] = .004 * (1 - epoch * .17)
        while streams:
            i = rng.integers(len(streams))
            try:
                _, x, a, c, mask, y = next(streams[i])
            except StopIteration:
                streams.pop(i)
                continue
            opt.zero_grad(set_to_none=True)
            z = net(x, a, c, mask)
            objective = loss(z, y, mask)
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        if epoch in (1, 3, 4):
            saved.append({k: w.clone() for k, w in net.state_dict().items()})
    return net, saved

@torch.no_grad()
def predict(net, saved, ds):
    net.eval()
    result = torch.zeros((len(ds[0][0]), 7))
    for state in saved:
        net.load_state_dict(state)
        for ix, x, a, c, mask, _ in batches(ds):
            pred = torch.stack(net(x, a, c, mask), 2)
            result[ix[mask]] += pred[mask]
    return (result / len(saved)).numpy()

def ensemble(day, count):
    train = [read(i) for i in range(min(5, day - 1))]
    held = read(day) if day < 5 else None
    prior = np.load(cache / 'step5/new_8.npy') if day == 8 else None
    scores = []
    print(day, 'loaded', round(time.monotonic() - started, 1), flush=True)
    for k in range(count):
        seed = 6205 + k * 173
        net, saved = fit(train, seed)
        blocks = []
        offset = 0
        for d in [day] if day < 5 else range(8, 13):
            size = pd.read_parquet(source / f'features_{d}.parquet', columns=['category']).shape[0]
            ds = held if held is not None else read(d, prior[offset:offset + size])
            blocks.append(predict(net, saved, ds))
            offset += size
            del ds
        scores.append(np.concatenate(blocks))
        np.save(folder / f'scout_{k + 1}_{day}.npy', np.mean(scores, axis=0))
        print(day, seed, round(time.monotonic() - started, 1), flush=True)

if __name__ == '__main__':
    started = time.monotonic()
    for d in map(int, sys.argv[2:]):
        ensemble(d, int(sys.argv[1]))
        gc.collect()

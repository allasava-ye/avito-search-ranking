import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from torch import nn

from final_rank.foundation.common import active
from metric import ideal, sizes
from ranking.network import convert

source = Path('.cache/step6')
out = Path('.cache/fifth/neural')
out.mkdir(exist_ok=True, parents=True)
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
torch.set_num_threads(2)
torch.set_num_interop_threads(1)

features = (
    'category pctr price age user_item_views_7d user_logcat_views_7d user_item_hours_since_view '
    'user_logcat_hours_since_view price_vs_user_logcat_median_7d prob_rank prob_z prob_gap prob_std cost_rank '
    'fresh_rank hist_close hist_rank txt_tlen txt_tri txt_cover txt_num_cover txt_num_conflict txt_fuzzy txt_count '
    'txt_exact txt_tnum txt_twords txt_code_cover size txt_compact txt_unit_cover txt_qnum txt_qlen txt_qwords '
    'txt_new cost_z fresh_z prob_mean cost_std prob_ties hist_count user_views_7d txt_precision txt_jac txt_order '
    'txt_masked txt_caps txt_punct txt_price_diff txt_latin txt_match_p sem_cos cross w_rare w_num_extra '
    'w_soft_min w_phrase w_used w_defect w_precision w_accessory w_condition w_authenticity w_gap '
    'w_model w_partial w_num_dist exp_local_count exp_local_overlap exp_item_count exp_item_minutes '
    'exp_profile_overlap g_budget_rank g_budget_delta g_last_item g_density g_age_density g_dominated g_round '
    'g_p_cost g_p_age g_p_budget g_familiar g_revisit g_price_gap g_fresher nb_peer_p nb_pressure '
    'nb_popular_shape nb_peer_budget nb_seen_product nb_seen_strength nb_weighted_query path_steps path_missing '
    'path_numeric path_cost path_history path_prior path_seen path_promoted path_recurring path_overlap '
    'history_delta aff_band aff_fresh aff_budget_gap aff_rank_gap aff_tilt var_part var_pack var_template '
    'var_discount var_margin var_dominated var_role_cost var_unit_cost var_variants inn_prior inn_count '
    'inn_delta inn_lift inn_flips inn_local inn_drift seq_all_cohort seq_logit cross_std sem_cos_std '
    'txt_tri_std w_precision_std age_std price_std path_missing_std txt_tlen_std vol_price vol_age vol_history '
    'vol_vocab vol_embedding vol_exact time_new time_low time_repeat price_logit match_price past_relative '
    'seen_candidate interest repeat_rel competition cost_integer pctr_zero similar_price above log_words'
).split()

peers = (
    'sim_delta quality graph_age graph_price graph_prob graph_view graph_cheap close_cheap close_logprice '
    'close_prob closest premium diff_qual density_p density_cross rel_view alt_match other_price rivals '
    'rivals_ok recall_qual recall_last rel_sim_delta rel_close_logprice rel_closest rel_graph_rare'
).split()

tags = 'matched clash total number_exact size_miss year_miss code_miss seen_yes seen_no prior_yes prior_no'.split()
trace = (
    'linked pause repeats prior_score prev_interest previous_p delta_p hidden text_bias price_bias win_title '
    'win_price win_joint cover_shift terms_shift expected_p centered_p top_p top_seen opposite prior_visit old_bid'
).split()


def read(day, stats):
    main = pd.read_parquet(source / f'features_{day}.parquet', columns=features)
    blocks = [main]
    for prefix, columns in [('peers', peers), ('tags', tags), ('paths/trace', trace)]:
        block = pd.read_parquet(source / f'{prefix}_{day}.parquet', columns=columns)
        blocks.append(block.add_prefix(prefix + '_'))
    frame = active(day)
    n = sizes(frame.search_id).astype('i8')
    assert n.sum() == len(main) and all(len(block) == len(main) for block in blocks)
    starts = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)

    def z(v):
        v = np.nan_to_num(v.to_numpy('f')).astype(float)
        v -= (np.add.reduceat(v, starts) / n)[g]
        return (v / np.sqrt(np.add.reduceat(v * v, starts) / n)[g].clip(0.00001)).clip(-2.8, 2.8)

    cp = z(main.prob_z)
    price, fresh, budget = -z(main.price_std), -z(main.age_std), z(main.past_relative)
    exact = 0.42 * z(main.cross) + 0.25 * z(main.sem_cos) + 0.33 * z(main.txt_tri)
    interest = z(main.user_item_views_7d)
    prior = 0.45 * cp + 0.18 * exact + 0.085 * price + 0.055 * fresh + 0.07 * budget + 0.12 * interest
    anchors = np.column_stack(
        [
            prior,
            1.52 * cp,
            1.12 * price + 0.12 * cp,
            -0.85 * price + 0.25 * cp,
            1.3 * fresh,
            1.4 * budget + 0.65 * interest,
            1.68 * exact + 0.28 * cp,
            0.12 * cp,
        ]
    ).astype('f')
    all_features = pd.concat(blocks, axis=1)
    x, c = convert(all_features, stats)
    y = np.zeros((len(x), 2), dtype='f')
    if day < 5:
        labels = frame.target.to_numpy(dtype='f')
        y[:, 0] = labels / ideal(labels, n)[g]
        y[:, 1] = labels > 0
    return x, c, torch.from_numpy(anchors), torch.from_numpy(y), n


def batches(data, rng=None):
    x, c, anchors, y, n = data
    starts = n.cumsum() - n
    order = np.argsort(n + (rng.uniform(-1.6, 1.6, len(n)) if rng is not None else 0))
    slices = [order[i : i + 128] for i in range(0, len(order), 128)]
    if rng is not None:
        rng.shuffle(slices)
    for ids in slices:
        length = n[ids]
        col = np.arange(length.max())
        mask = torch.from_numpy(col < length[:, None])
        idx = torch.from_numpy(np.minimum(starts[ids, None] + col, len(x) - 1))
        yield idx, x[idx], c[starts[ids]], anchors[idx], mask, y[idx]


class Preference(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.category = nn.Embedding(512, 8)
        self.row = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.23))
        self.pool = nn.Linear(64, 16)
        self.context = nn.Sequential(nn.Linear(40, 48), nn.SiLU(), nn.Dropout(0.12), nn.Linear(48, 64))
        self.rate = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Dropout(0.14), nn.Linear(32, 9))
        self.gate = nn.Sequential(nn.Linear(56, 32), nn.SiLU(), nn.Linear(32, 1))
        self.bias = nn.Linear(40, 8)
        self.temperature = nn.Parameter(torch.zeros(8))

    def forward(self, x, cat, anchors, mask):
        v = self.row(x)
        keep = mask[:, :, None]
        n = keep.sum(1)
        p = self.pool(v)
        center = (p * keep).sum(1) / n
        spread = (((p - center[:, None]).square() * keep).sum(1) / n + 1.0e-5).sqrt()
        global_x = torch.cat((self.category(cat), center, spread), 1)
        preference = self.context(global_x).tanh()
        rate = self.rate(v * (1 + preference[:, None]))
        a = anchors * (1 + 0.5 * self.temperature.tanh())
        prior = a.masked_fill(~keep, -1.0e3).softmax(1)
        insight = prior.transpose(1, 2) @ p - center[:, None]
        gate_input = torch.cat((insight, global_x[:, None].expand(-1, 8, -1)), 2)
        gate = (self.gate(gate_input).squeeze(2) + self.bias(global_x)).log_softmax(1)
        logits = a + rate[:, :, :1] + 0.55 * rate[:, :, 1:]
        cond = logits.masked_fill(~keep, -1.0e3).log_softmax(1)
        mixture = torch.logsumexp(cond + gate[:, None], 2)
        return mixture, cond, gate


def loss(outputs, y):
    mixture, cond, gate = outputs
    u, events = y.unbind(2)
    ce = -(u * mixture).sum(1)
    joint = torch.logsumexp(gate + (events[:, :, None] * cond).sum(1), 1)
    scale = u.sum(1) / events.sum(1).clamp(min=1)
    return (0.65 * ce - 0.35 * joint * scale).mean()


@torch.no_grad()
def predict(net, data):
    net.eval()
    pred = torch.empty(len(data[0]))
    for idx, x, c, a, mask, _ in batches(data):
        pred[idx[mask]] = net(x, c, a, mask)[0][mask]
    return pred.numpy()


def fit(train, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Preference(train[0][0].shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0038, weight_decay=0.055)
    snapshots = []
    for epoch in range(1, 8):
        net.train()
        streams = [iter(batches(ds, rng)) for ds in train]
        opt.param_groups[0]['lr'] = 0.0038 * max(0.28, 1 - (epoch - 1) * 0.13)
        while streams:
            i = rng.integers(len(streams))
            try:
                _, x, c, a, mask, y = next(streams[i])
            except StopIteration:
                streams.pop(i)
                continue
            opt.zero_grad(set_to_none=True)
            z = loss(net(x, c, a, mask), y * mask[:, :, None])
            z.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if epoch in (3, 5, 7):
            snapshots.append({k: w.clone() for k, w in net.state_dict().items()})
    return net, snapshots


def ensemble(day, count):
    stats = {}
    train = [read(i, stats) for i in range(min(5, day - 1))]
    held = read(day, stats) if day < 5 else None
    acc = []
    for j in range(count):
        seed = 1045 + 301 * j
        net, snapshots = fit(train, seed)
        values = []
        for d in [day] if day < 5 else range(8, 13):
            test = held if held is not None else read(d, stats)
            part = []
            for state in snapshots:
                net.load_state_dict(state)
                part.append(predict(net, test))
            values.append(np.array(part))
            del test
        scores = np.concatenate(values, 1)
        assert np.isfinite(scores).all()
        acc.append(scores)
        print('день', day, 'модель', j + 1, flush=True)
    np.save(out / f'avg_{count}_{day}.npy', np.mean(acc, axis=(0, 1)))


if __name__ == '__main__':
    for d in map(int, sys.argv[2:]):
        ensemble(d, int(sys.argv[1]))
        gc.collect()

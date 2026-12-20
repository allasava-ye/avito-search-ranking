import os
import sys
import time
from pathlib import Path

for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[name] = '2'

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from torch import nn

sys.path.append(str(Path.cwd()))
from metric import evaluate, ideal, sizes

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
pa.set_cpu_count(2)
pa.set_io_thread_count(1)
cache = Path('.cache')
folder = cache / 'sixteenth/personal'


def segments(day):
    cols = ['search_id', 'item_id', 'user_views_7d', 'item_age_days', 'target']
    f = pd.read_parquet(cache / f'day_{day}.parquet', columns=cols)
    n = sizes(f.search_id)
    start = n.cumsum() - n
    valid = np.maximum.reduceat(f.target.to_numpy(), start) > 0
    views = f.user_views_7d.fillna(-1).to_numpy('i')
    item = pd.factorize(f.item_id)[0]
    idx = np.lexsort((np.arange(len(f)), f.item_age_days.to_numpy(), views, item))
    i, j = idx[:-1], idx[1:]
    same = (item[i] == item[j]) & (views[i] == views[j]) & (views[i] >= 0)
    def mark(rows):
        seen = np.zeros(len(f), bool)
        seen[rows[same]] = True
        return np.maximum.reduceat(seen, start)[valid]
    return mark(i), mark(j)


def matrix(day):
    cols = ['search_id', 'item_id', 'pctr', 'price', 'item_age_days', 'user_logcat_hours_since_view']
    f = pd.read_parquet(cache / f'day_{day}.parquet', columns=cols + (['target'] if day < 5 else []))
    if day < 5:
        f = f[f.groupby('search_id', sort=False).target.transform('max') > 0].reset_index(drop=True)
    assert f.search_id.is_monotonic_increasing
    assert not (f.search_id.eq(f.search_id.shift()) & f.item_id.le(f.item_id.shift())).any()
    n = sizes(f.search_id)
    start = n.cumsum() - n
    g = np.arange(len(n)).repeat(n)
    y = f.target.to_numpy('f') if day < 5 else np.zeros(len(f), 'f')
    gain = (y / ideal(y, n)[g]).astype('f') if day < 5 else y
    fields = ('size cat price age fresh brandnew p known hist views focus share item last repeat lastcat '
              'money budget distance hasbudget len tokens qlen qtokens exact recall precision nq nt nmiss '
              'nextra number prefix substring same ratio token partial marks single capital strength '
              'price_delta price_std price_z price_pct price_med age_std age_z age_pct age_delta '
              'p_delta p_std p_z p_pct p_gap p_floor p_med distance_delta distance_z distance_pct '
              'strength_delta strength_std strength_pct len_delta len_z focus_delta recall_delta '
              'ratio_delta exact_delta nmiss_delta precision_delta lastcat_delta tokens_delta '
              'near_share near_strong equal_share sim_share sim_strong best_share cheap_share '
              'recent_share intent_share family_share family_strong').split()
    a = pd.read_parquet(cache / 'fifteenth' / f'market_{day}.parquet', columns=fields)
    np.testing.assert_array_equal(a.p, f.pctr.to_numpy('f'))
    np.testing.assert_array_equal(a['size'], n[g])
    np.testing.assert_array_equal(a.price, np.log1p(f.price.to_numpy('f')))
    x = {k: a[k].to_numpy() for k in a}
    p, lp, age, pc, ac, tc, h, budget, seen = (x[k] for k in
        ['p', 'price', 'age', 'price_pct', 'age_pct', 'strength_pct', 'focus', 'budget', 'repeat'])
    def avg(v):
        return (np.add.reduceat(v.astype('f'), start) / n).astype('f')[g]
    def high(v):
        return np.maximum.reduceat(v, start)[g]
    def low(v):
        return np.minimum.reduceat(v, start)[g]
    def centered(v):
        return v - avg(v)
    def normalize(v, epsilon):
        z = centered(v)
        return z / np.sqrt(avg(z * z) + epsilon ** 2)
    raw = f.price.to_numpy()
    lastcat = f.user_logcat_hours_since_view.fillna(-1).to_numpy('f')
    since = np.log1p(lastcat.clip(0) / 24)
    fresh = ((since > age) & (lastcat > 0)).astype('f')
    relevant = x['hasbudget'] * np.tanh(h / 2)
    user = x['views']
    cost = x['price_z']
    previously = high(seen)
    seen_cost = np.where(previously, avg(lp * seen) / avg(seen).clip(.001), lp)
    delta = lp - seen_cost
    measured = x['distance']
    low_distance = measured - low(measured)
    closeness = np.exp(-measured / .38) * relevant
    band = (avg(p) > .175).astype('f')
    high_domain = np.where((high(h) - low(h)) > .01, p > .174, band).astype('f')
    scale = .026 + .015 * high_domain
    calibrated = ((p - .072 - .198 * high_domain) / scale).clip(-3, 5)
    ctr = normalize(calibrated, .45)
    rank = x['p_pct']
    top = (1 - rank) * n[g]
    confidence = x['p_std'] / scale
    log_ctr = np.log(.01 + p)
    relative = x['price_med']
    trend = avg(ctr * cost)
    common_price = np.log1p(x['equal_share'] * n[g])
    savings = np.tanh(-relative) * np.tanh(x['price_std'])
    similar = x['near_share']
    peer = np.exp(-abs(relative) / .55)
    z = [ctr, (rank - .5) * 3, (tc - .5) * 3, -cost, (.5 - ac) * 3, closeness,
         seen * 3, -x['distance_z'], -abs(cost), x['strength_delta'], -x['age_z'],
         x['p_z'], centered(calibrated), calibrated,
         normalize(log_ctr, .35), np.tanh(x['p_delta'] / .04),
         np.maximum(0, p - .30) / .045, np.minimum(0, p - .23) * band / .04,
         rank ** 5, np.exp(-top / 2), x['p_gap'] / .05, x['p_floor'] / .05,
         np.tanh(x['p_med'] / .035), ctr - trend * cost,
         ctr * band, ctr * (1 - band), x['p_z'] * confidence.clip(0, 1.5),
         x['item'] * 2, seen * (x['last'] - x['lastcat']), previously,
         delta, abs(delta), seen * (x['last'] - 3), fresh, fresh * relevant,
         (age - since).clip(-2, 2) * (lastcat > 0), x['focus_delta'], h - high(h),
         x['lastcat_delta'], x['share'] - high(x['share']), np.tanh(budget),
         budget.clip(-3, 3) * relevant, measured, low_distance, x['distance_delta'],
         x['distance_pct'] * x['hasbudget'], centered(closeness) * 2,
         x['price_delta'], relative, abs(relative), pc * 3 - 1.5, (pc - .5) ** 2 * 6,
         savings, common_price, peer, similar, x['near_strong'], x['sim_share'],
         x['sim_strong'], x['family_share'], x['family_strong'], x['best_share'] * 5,
         x['cheap_share'] * 3, x['recent_share'] * 3, x['intent_share'] * 3,
         (raw == 0) * 2, raw % 100 == 0, raw % 1000 == 0, raw % 10 == 9,
         raw % 100 >= 90, raw % 10 != 0, (lp - 8) * .5, (age - 4.5) * .5,
         x['age_delta'] / 2, x['fresh'] * 2, x['brandnew'], x['len_delta'] / 13,
         x['tokens_delta'] / 2, x['len_z'], x['capital'], x['marks'] / 2,
         x['single'] / 2, x['nt'] / 2, x['nextra'] / 2, x['exact_delta'] * 2,
         x['precision_delta'] * 2, x['recall_delta'] * 2, x['ratio_delta'] * 3,
         x['nmiss_delta'] * 2, centered(x['token']) * 3, centered(x['partial']) * 3,
         x['prefix'], x['same'], x['substring'], x['number'], x['nmiss'],
         x['exact'], x['recall'], x['precision'], x['ratio'], x['token'], x['partial']]
    c = [x['cat'], band, (user - 4) * .5, x['known'], x['hist'], avg(h) / 3,
         avg(x['share']), avg(x['lastcat']) - 3, avg(relevant), avg(measured),
         avg(np.tanh(budget)), avg(closeness), avg(fresh), previously,
         avg(seen) * 10, trend, avg(ctr * x['age_z']), avg(ctr * x['strength_delta']),
         avg(ctr * x['distance_z']), avg(cost * x['strength_delta']), avg(similar),
         avg(lp) - 8, x['price_std'], high(lp) - avg(lp), avg(age) - 4.5, x['age_std'],
         avg(x['brandnew']), avg(x['strength']), x['strength_std'], avg(x['exact']),
         (x['qlen'] - 15) / 12, x['nq'], x['qtokens'] / 3, x['size'] / 35 - 1,
         avg(calibrated), avg(confidence), high(ctr), avg(ctr ** 3)]
    rows = np.column_stack(z).astype('f').clip(-4, 4)
    context = np.column_stack([a[start] for a in c]).astype('f')
    context[:, 1:] = context[:, 1:].clip(-3, 3)
    assert np.isfinite(rows).all() and np.isfinite(context).all()
    return torch.from_numpy(rows), torch.from_numpy(context), torch.from_numpy(gain), n, y


def batches(data, rng=None):
    rows, ctx, gain, n, _ = data
    starts = n.cumsum() - n
    groups = []
    for width in np.unique((n - 1) // 10):
        ids = np.flatnonzero((n - 1) // 10 == width)
        if rng is not None:
            rng.shuffle(ids)
        groups.extend(np.array_split(ids, 1 + len(ids) // 120))
    if rng is not None:
        rng.shuffle(groups)
    for ids in groups:
        pos = np.arange(n[ids].max())
        mask = torch.from_numpy(pos < n[ids, None])
        ix = torch.from_numpy(starts[ids, None] + np.minimum(pos, n[ids, None] - 1))
        yield ids, ix, mask, rows[ix], ctx[ids], gain[ix] * mask


class Preference(nn.Module):
    def __init__(self, width, context):
        super().__init__()
        self.category = nn.Embedding(512, 6)
        self.context = nn.Sequential(nn.Linear(context + 5, 24), nn.SiLU(), nn.Dropout(.18),
                                     nn.Linear(24, 21))
        self.rows = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Dropout(.22),
                                  nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 8))

    def forward(self, x, c, mask):
        v = self.context(torch.cat([self.category(c[:, 0].long()), c[:, 1:]], 1))
        shared = self.rows(x)
        coeff = v[:, :12].tanh()
        bias = (coeff[:, None] * x[:, :, :12]).sum(2) * .16
        bias = bias + .25 * x[:, :, 0] + .1 * x[:, :, 2] + .08 * x[:, :, 4] + .26 * x[:, :, 6]
        logits = shared[:, :, :1] + bias[:, :, None] + shared[:, :, 1:7]
        logchoice = logits.masked_fill(~mask[:, :, None], -1000.).log_softmax(1)
        logmix = v[:, 12:18].log_softmax(1)
        score = (logmix[:, None] + logchoice).logsumexp(2)
        return score, logmix, logchoice, v[:, 18:], shared[:, :, 7] + bias


def objective(pred, gain, repeat, mask):
    score, mix, choice, state, solo = pred
    clicked = (gain > 0).float()
    count = clicked.sum(1)
    labels = torch.stack([repeat[:, 0], repeat[:, 1], (count == 1).float()], 1)
    aux = nn.functional.binary_cross_entropy_with_logits(state, labels, reduction='none').mean(1)
    one = -(solo.masked_fill(~mask, -1000.).log_softmax(1) * gain).sum(1)
    main = -(score * gain).sum(1)
    joint = -(mix + (choice * clicked[:, :, None]).sum(1)).logsumexp(1) / count
    weight = 1. - .58 * repeat[:, 0] - .12 * repeat[:, 1]
    return (weight * (.78 * main + .3 * joint + .21 * one * ((count == 1).float() + .2)) + .2 * aux).mean()


def train(data, seen, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Preference(data[0][0].shape[1], data[0][1].shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.08)
    saved = []
    for epoch in range(7):
        model.train()
        streams = [iter(batches(ds, rng)) for ds in data]
        opt.param_groups[0]['lr'] = .004 * (1 - .13 * epoch)
        remaining = list(range(len(streams)))
        while remaining:
            i = rng.choice(remaining)
            try:
                ids, ix, mask, rows, ctx, gain = next(streams[i])
            except StopIteration:
                remaining.remove(i)
                continue
            opt.zero_grad(set_to_none=True)
            loss = objective(model(rows, ctx, mask), gain, seen[i][ids], mask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        if epoch in [2, 4, 6]:
            saved.append({k: w.clone() for k, w in model.state_dict().items()})
    return model, saved


@torch.no_grad()
def predict(members, data):
    n = data[3]
    scores = torch.zeros(len(data[0]))
    for model, saved in members:
        model.eval()
        for state in saved:
            model.load_state_dict(state)
            for _, ix, mask, rows, ctx, _ in batches(data):
                z, _, _, _, solo = model(rows, ctx, mask)
                out = .90 * z + .10 * solo
                scores[ix[mask]] += out[mask]
    z = scores.numpy() / sum(len(saved) for _, saved in members)
    z -= np.repeat(np.add.reduceat(z, n.cumsum() - n) / n, n)
    return z


def main(days, count):
    folder.mkdir(exist_ok=True, parents=True)
    data, seen = [], []
    start = time.monotonic()
    for d in days:
        m = min(5, d - 1)
        while len(data) < m:
            i = len(data)
            data.append(matrix(i))
            seen.append(torch.from_numpy(np.column_stack(segments(i)).astype('f')))
        members = []
        for j in range(count):
            members.append(train(data[:m], seen[:m], 16753 + 1531 * j))
            print(d, j, round(time.monotonic() - start, 1), flush=True)
        scores = []
        for day in ([d] if d < 5 else range(8, 13)):
            held = matrix(day)
            z = predict(members, held)
            scores.append(z)
            if day < 5:
                n, y = held[3:]
                value = evaluate(y, n, z)
                after, before = segments(d)
                print(d, len(z), len(n), z.std(), value.mean(), (~after).sum(), value[~after].mean(),
                      value[~(after | before)].mean(), flush=True)
            del held
        z = np.concatenate(scores)
        assert np.isfinite(z).all() and z.ndim == 1 and z.dtype == np.float32
        if d == 8:
            assert len(z) == 979632
        np.save(folder / f'score_{d}.npy', z)


if __name__ == '__main__':
    main(list(map(int, sys.argv[1:] or [2, 3, 4, 8])), 3)

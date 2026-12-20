from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from metric import sizes, ideal
from rank15 import ranks
from functools import lru_cache

import torch
from torch import nn

folder = Path('.cache/sequence')
seeds = [325, 817, 4003]
modes = ['prior', 'full', 'utility', 'short']

torch.set_num_threads(2)
torch.set_num_interop_threads(1)


@lru_cache(maxsize=1)
def data(d):
    cols = 'search_id item_id item_age_days price pctr location_id category query user_logcat_hours_since_view user_views_7d user_item_views_7d user_logcat_views_7d user_logcat_median_view_price_7d'.split()
    if d < 5:
        cols += ['target']
    t = pd.read_parquet(f'.cache/day_{d}.parquet', columns=cols)
    n = sizes(t.search_id)
    s = n.cumsum() - n
    g = np.arange(len(n)).repeat(n)
    v = lambda name: t[name].fillna(-1).to_numpy(float)
    p = v('pctr')
    price = np.log1p(v('price').clip(0))
    age = v('item_age_days')
    views = v('user_views_7d')
    item = pd.factorize(t.item_id)[0]
    sort = np.lexsort((np.arange(len(g)), age, views, item))
    q = pd.factorize(t['query'].fillna('').str.lower().str.strip())[0]

    def norm(a):
        e = a - (np.add.reduceat(a, s) / n)[g]
        sd = np.sqrt(np.add.reduceat(e * e, s) / n)[g]
        return e / (sd + 0.001), sd

    pn, sd = norm(p)
    rank = ranks(p, n)
    usertime = v('user_logcat_hours_since_view') * 3600
    count = v('user_logcat_views_7d')
    seen = v('user_item_views_7d')
    budget = v('user_logcat_median_view_price_7d')
    base = np.column_stack(
        [
            p,
            p > 0.174,
            pn,
            rank,
            sd,
            n[g],
            price,
            norm(price)[0],
            np.log1p(age),
            norm(np.log1p(age))[0],
            views,
            views > 0,
            seen,
            count,
            usertime > 0,
            v('category'),
            abs(price - np.log1p(budget.clip(0))),
        ]
    ).astype('f')
    y = v('target') if d < 5 else np.zeros(len(g))
    active = (np.maximum.reduceat(y, s) > 0) if d < 5 else np.ones(len(n), bool)
    return dict(
        n=n,
        s=s,
        g=g,
        views=views,
        age=age,
        item=item,
        p=p,
        q=q,
        pn=pn,
        rank=rank,
        tm=usertime,
        c=count,
        seen=seen,
        b=budget,
        loc=v('location_id'),
        base=base,
        y=y,
        active=active,
        sort=sort,
    )


def pairs(x, mask):
    g, n, s, p, views, age, ids, tm, order = [
        x[k] for k in ['g', 'n', 's', 'p', 'views', 'age', 'item', 'tm', 'sort']
    ]
    order = order[mask[g[order]]]
    i, j = order[:-1], order[1:]
    valid = (views[i] == views[j]) & (ids[i] == ids[j]) & (views[i] >= 0)
    i, j = i[valid], j[valid]
    future = np.full(len(p), -1)
    past = future.copy()
    future[i] = j
    past[j] = i

    def changes(i, j):
        a, b = g[i], g[j]
        keys, t, c = np.unique(a * len(n) + b, return_inverse=True, return_counts=True)

        def med(z):
            k = np.lexsort((z, t))
            end = c.cumsum() - 1
            return 0.5 * (z[k[end - c // 2]] + z[k[end - (c - 1) // 2]])

        def avg(z):
            return np.bincount(t, weights=z) / c

        def peer(z):
            return (np.bincount(t, weights=z)[t] - z) / (c[t] - 1).clip(1)

        def hi(z):
            u = np.full(len(c), -np.inf)
            np.maximum.at(u, t, z)
            return u[t]

        def rel(z):
            return z - avg(z)[t]

        x1, x2 = p[i], p[j]
        jump = x2 - x1
        dt = (age[j] - age[i]) * 86400
        lag = med(dt)[t]
        err = np.abs(tm[j] - tm[i] - dt)
        clock = (tm[i] > 0) & (tm[j] > 0) & (err < 10)
        time = np.where(clock, tm[j] - tm[i], lag)
        ratio = np.log((x2 + 0.001) / (x1 + 0.001))
        diff = jump - med(jump)[t]
        relative = ratio - med(ratio)[t]
        tilt = avg(rel(x1) * rel(x2)) / (avg(rel(x1) ** 2) + 1.0e-5)
        pred = rel(x2) - tilt[t] * rel(x1)
        noise = avg(abs(diff))[t]
        positive = np.maximum(jump, 0)
        num = avg(positive)[t] * c[t]
        close = abs(jump) < 0.004
        inc = jump > 0.01
        high = x1 > 0.174
        future2 = future[j]
        prev = past[i]
        last = np.where(prev >= 0, x1 - p[prev], 0)
        after = np.where(future2 >= 0, p[future2] - x2, 0)
        order1 = np.lexsort((-diff, t))
        rk = np.empty(len(i), int)
        rk[order1] = np.arange(len(i)) - (c.cumsum() - c)[t]
        y = dt / (np.maximum(age[i], age[j]) + 0.01)
        return np.column_stack(
            [
                jump,
                abs(jump),
                ratio,
                x2,
                x2 > 0.174,
                high != (x2 > 0.174),
                dt,
                time,
                lag,
                abs(lag - dt),
                clock,
                err,
                hi(clock),
                peer(clock),
                tm[j] > 0,
                x['c'][i] == x['c'][j],
                x['b'][i] == x['b'][j],
                x['q'][i] == x['q'][j],
                x['loc'][i] == x['loc'][j],
                x['rank'][j],
                x['pn'][j],
                x['pn'][j] - x['pn'][i],
                x['rank'][i] - x['rank'][j],
                c[t],
                c[t] / n[a],
                c[t] / n[b],
                n[b],
                med(jump)[t],
                peer(jump),
                peer(abs(jump)),
                peer(close),
                peer(inc),
                peer(jump < -0.01),
                diff,
                relative,
                noise,
                diff / (noise + 0.0005),
                tilt[t],
                pred,
                pred / (avg(abs(pred))[t] + 0.0001),
                hi(jump),
                hi(-jump),
                jump - hi(jump),
                jump + hi(-jump),
                positive / (num + 0.0001),
                rk,
                rk / c[t],
                last,
                after,
                prev >= 0,
                future2 >= 0,
                after + jump,
                last + jump,
                np.where(prev >= 0, (age[i] - age[prev]) * 86400, 0),
                np.where(future2 >= 0, (age[future2] - age[j]) * 86400, 0),
                y,
            ]
        ).astype('f')

    feats = changes(i, j)
    loc = np.flatnonzero((future >= 0) | (past >= 0))
    idx = np.full(len(g), -1)
    idx[loc] = np.arange(len(loc))
    forward = np.zeros((len(loc), feats.shape[1]), 'f')
    back = np.zeros_like(forward)
    forward[idx[i]] = feats
    back[idx[j]] = feats
    return loc, np.column_stack([x['base'][loc], future[loc] >= 0, past[loc] >= 0, forward, back])


def training(d):
    x = data(d)
    chunks = []
    for seed in [None, 5911, 73419]:
        mask = (
            np.ones(len(x['n']), bool) if not seed else np.random.default_rng(seed + d).random(len(x['n'])) < 0.31
        )
        rows, v = pairs(x, mask)
        n = x['n']
        g = x['g'][rows]
        target = x['y'][rows]
        gain = target / ideal(x['y'], n).clip(1)[g]
        chunks.append((v, target, gain, np.full(len(rows), d), np.full(len(rows), 0.6 if not seed else 1.0)))
    return tuple(np.concatenate(a) for a in zip(*chunks))


def fit(tr, mode):
    x, y, u, d, w = tr
    w = w * (np.where(d >= 3, 1.0, 0.26) if d.max() >= 3 else 1.0)
    params = dict(
        objective='binary',
        verbosity=-1,
        num_leaves=13,
        learning_rate=0.065,
        num_threads=2,
        seed=625,
        lambda_l2=5,
        min_data_in_leaf=65,
        max_bin=96,
        feature_fraction=0.82,
        deterministic=True,
        force_col_wise=True,
    )
    label = (y > 0).astype(float)
    if mode == 'utility':
        w = w * np.where(y > 0, u, 1.0)
        params.update(num_leaves=19, seed=738)
    elif mode == 'prior':
        x = x[:, :17]
    elif mode == 'short':
        x = x[d == d.max()]
        w = w[d == d.max()]
        label = label[d == d.max()]
        params.update(num_leaves=9, seed=453)
    else:
        w = w * (1 + 0.75 * (y == 3))
    model = lgb.train(
        params, lgb.Dataset(x, label=label, weight=w), num_boost_round=105 if mode != 'prior' else 70
    )
    model.save_model(str(folder / f'{mode}{int(d.max())}.txt'))
    return model


def infer(x, mask, models):
    loc, v = pairs(x, mask)
    idx = np.flatnonzero((mask & x['active'])[x['g']])
    select = x['active'][x['g'][loc]]
    j = np.searchsorted(idx, loc[select])
    assert np.array_equal(idx[j], loc[select])

    def pred(mode):
        a = v[:, :17] if mode == 'prior' else v
        return models[mode].predict(a[select], raw_score=True, num_threads=2)

    prior = pred('prior')
    fill = lambda a: np.bincount(j, weights=a, minlength=len(idx))
    vals = {mode: fill(pred(mode) - prior) for mode in models if mode != 'prior'}
    return vals


def design(x, mask):
    loc, v = pairs(x, mask)
    n = x['n'][mask & x['active']]
    selected = np.flatnonzero((mask & x['active'])[x['g']])
    include = x['active'][x['g'][loc]]
    j = np.searchsorted(selected, loc[include])
    v = v[include]
    assert np.array_equal(selected[j], loc[include])
    p = v[:, 0]
    ctx = np.column_stack(
        [
            v[:, 1],
            v[:, 11] > 0,
            np.log1p(v[:, 11].clip(0)),
            v[:, 12] > 0,
            v[:, 14],
            np.log1p(v[:, 3]),
            v[:, 2],
            p,
            v[:, 17:19],
        ]
    )

    def part(V, on, reverse):
        d = V[:, 0]
        a = V[:, 3] if reverse else p
        gap = np.abs(d)
        high = a > 0.174
        spike = (abs(a - 0.23) < 0.012) & (abs(d - 0.05) < 0.009)
        err = (V[:, 11] < 10) & (V[:, 14] > 0)
        w = V[:, 6]
        scaled = np.column_stack(
            [
                np.log1p(w.clip(0)),
                np.log1p(V[:, 23]),
                np.log1p(V[:, 9]),
                err,
                high,
                spike,
                (d > 0.01),
                (d < -0.01),
                gap < 0.004,
                np.tanh(d / 0.012),
                np.tanh(d / 0.035),
                np.tanh(V[:, 33] / 0.012),
                np.tanh(V[:, 35] / 0.005),
                np.tanh(V[:, 47] / 0.014),
                np.tanh(V[:, 48] / 0.014),
                w < 10,
                w < 60,
                w > 3600,
                V[:, [2, 5, 10, 12, 13, 14, 15, 16, 17, 18, 21, 24, 25, 30, 31, 32, 36, 39, 42, 44, 46, 49, 50]],
            ]
        )
        return scaled * on[:, None]

    X = np.column_stack([ctx, part(v[:, 19:75], v[:, 17], False), part(v[:, 75:], v[:, 18], True)]).astype('f')
    assert np.isfinite(X).all()
    return n, j, X


def train_data(d):
    x = data(d)
    m = np.ones(len(x['n']), bool)
    n = x['n'][x['active']]
    active = x['active'][x['g']]
    y = x['y'][active]
    weight = y / ideal(y, n).repeat(n)
    if d < 2:
        r = x['rank'][active]
    else:
        r = np.load(f'.cache/fourteenth/panel_{d}.npy')[:, 0].astype('i')
    out = []
    fold = np.random.default_rng(905 + d).integers(3, size=len(m))
    for k in range(4):
        mask = (fold == k) if k < 3 else m
        lengths, j, a = design(x, mask)
        rows = mask[x['active']].repeat(n)
        base = -0.5 * np.log(r[rows])
        gain = weight[rows]
        grouped = np.arange(len(lengths)).repeat(lengths)
        mass = np.add.reduceat(gain, lengths.cumsum() - lengths)
        rem = np.exp(base)
        rem[j] = 0
        neutral = np.bincount(grouped, weights=rem, minlength=len(lengths))
        u, groups, counts = np.unique(grouped[j], return_inverse=True, return_counts=True)
        w = 0.50 if k == 3 else 1.0
        out.append(
            (a, counts, base[j], gain[j], mass[u], neutral[u], np.full(len(u), w * (0.55 if d < 3 else 1.0)))
        )
    return tuple(np.concatenate(t) for t in zip(*out))


class Event(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(width, 40), nn.SiLU(), nn.Dropout(0.12), nn.Linear(40, 24), nn.SiLU()
        )
        self.out = nn.Sequential(nn.Linear(72, 20), nn.SiLU(), nn.Linear(20, 1))

    def forward(self, x, g, n):
        h = self.encode(x)
        aggregate = h.new_zeros((len(n), 24))
        avg = aggregate.index_add(0, g, h) / n[:, None]
        high = aggregate.scatter_reduce(0, g[:, None].expand_as(h), h, 'amax', include_self=False)
        return self.out(torch.cat([h, avg[g], high[g] - h], 1)).flatten().clamp(-5, 6)


def train(buf, d, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, n, b, u, m, t, w = [np.concatenate(v) for v in zip(*buf)]
    mean = x.mean(0)
    std = x.std(0).clip(0.01)
    x = torch.from_numpy(((x - mean) / std).clip(-4, 4))
    model = Event(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    s = n.cumsum() - n
    b, u, m, t, w = [torch.tensor(a, dtype=torch.float32) for a in [b, u, m, t, w]]
    print(d, seed, x.shape, flush=True)
    for epoch in range(8):
        model.train()
        order = rng.permutation(len(n))
        total = 0.0
        for start in range(0, len(n), 384):
            ids = order[start : start + 384]
            nn0 = n[ids]
            gg = np.arange(len(ids)).repeat(nn0)
            rows = (s[ids] - nn0.cumsum() + nn0)[gg] + np.arange(nn0.sum())
            opt.zero_grad(set_to_none=True)
            out = model(x[rows], torch.from_numpy(gg), torch.from_numpy(nn0))
            exp = (out + b[rows]).exp()
            den = t[ids].index_add(0, torch.from_numpy(gg), exp)
            loss = (m[ids].dot(den.log() * w[ids]) - u[rows].dot(out * w[ids][gg])) / len(
                ids
            ) + 0.005 * out.square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(ids)
        if epoch == 4:
            opt.param_groups[0]['lr'] = 0.0013
        print(d, seed, epoch, round(total / len(n), 6), flush=True)
    model.eval()
    torch.save((model.state_dict(), torch.from_numpy(mean), torch.from_numpy(std)), folder / f'event{d}_{seed}.pt')


def netset(end, weights):
    out = []
    for seed0 in seeds:
        st, mean, std = torch.load(weights / f'event{end}_{seed0}.pt', map_location='cpu', weights_only=True)
        model = Event(len(mean))
        model.load_state_dict(st)
        out.append((model.eval(), mean, std))
    return out


def predict(x, mask, net, trees, n):
    size, j, X = design(x, mask)
    np.testing.assert_array_equal(size, n)
    _, g, cnt = np.unique(np.arange(len(n)).repeat(n)[j], return_inverse=True, return_counts=True)
    y = np.zeros((n.sum(), len(net)))
    with torch.inference_mode():
        for k, (model, mean, std) in enumerate(net):
            y[j, k] = model(
                ((torch.from_numpy(X) - mean) / std).clip(-4, 4), torch.from_numpy(g), torch.from_numpy(cnt)
            ).numpy()
    v = infer(x, mask, trees)
    q = 0.35 * v['full'] + 0.35 * v['utility'] + 0.30 * v['short']
    return y.mean(1), q


def learn(end):
    folder.mkdir(exist_ok=True, parents=True)
    records = tuple(np.concatenate(v) for v in zip(*(training(d) for d in range(end))))
    data.cache_clear()
    for mode in modes:
        fit(records, mode)
    del records
    batches = [train_data(d) for d in range(end)]
    data.cache_clear()
    for seed in seeds:
        train(batches, end, seed)


def load(end, weights=folder):
    return netset(end, weights), {
        name: lgb.Booster(model_file=str(weights / f'{name}{end - 1}.txt')) for name in modes
    }


if __name__ == '__main__':
    import sys

    for end in sys.argv[1:]:
        learn(int(end))

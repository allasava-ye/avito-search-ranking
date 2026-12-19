import gc
import sys
from time import monotonic

import numpy as np
import pandas as pd
import torch
from common9 import days, prior, raw, seventh, train_days
from torch import nn
from torch.nn import functional as fn

from metric import ideal, sizes
from ranking.network import batches, convert, total

torch.set_num_threads(1)
if torch.get_num_interop_threads() > 1:
    torch.set_num_interop_threads(1)


def pack(k, stats):
    f = raw(k, 'item_age_days')
    n = sizes(f.search_id)
    s = np.cumsum(n) - n
    g = np.repeat(np.arange(len(n)), n)
    y = np.zeros(len(f), dtype='f')
    if k < 5:
        y = f.target.to_numpy(dtype='f', copy=True)
        y = (y / ideal(y, n)[g]).astype('f')
    x = pd.read_parquet(prior / f'features_{k}.parquet')
    b = pd.read_parquet(prior / f'peers_{k}.parquet').add_prefix('nb7_')
    t = pd.read_parquet(prior / f'tags_{k}.parquet').add_prefix('tag_')
    z = pd.read_parquet(prior / f'paths/trace_{k}.parquet').add_prefix('trace_')
    x = x.drop(columns=[c for c in x if c.startswith(('seq_', 'inn_'))]).copy()
    age = f.item_age_days.to_numpy(dtype='f8')
    for j in [1, 2, 3, 7]:
        u = np.exp(2j * np.pi * age * (1 / 7 if j == 7 else j))
        avg = (np.add.reduceat(u, s)[g] - u) / (n[g] - 1).clip(1)
        v = avg * np.conj(u)
        x[f'cos_{j}'] = v.real
        x[f'sin_{j}'] = v.imag
    anchor = (
        (
            0.56 * x.prob_z
            + 0.16 * x.cross_std
            + 0.09 * x.sem_cos_std
            - 0.1 * x.fresh_z
            - 0.15 * x.cost_z
            + 0.09 * x.past_relative
        )
        .fillna(0)
        .clip(-3, 3)
        .to_numpy(dtype='f', copy=True)
    )
    cols = pd.concat([x, b, t, z], axis=1)
    assert len(cols) == len(f) and cols.columns.is_unique
    xx, c = convert(cols, stats)
    return xx, c, torch.from_numpy(anchor), torch.from_numpy(y), n


def load(parts, stats):
    n = np.concatenate([sizes(raw(i).search_id) for i in parts])
    z = []
    pos = 0
    for i in parts:
        *vals, n1 = pack(i, stats)
        m = int(n1.sum())
        if not z:
            z = [v.new_empty((int(n.sum()), *v.shape[1:])) for v in vals]
        for a, b in zip(z, vals, strict=True):
            a[pos : pos + m].copy_(b)
        pos += m
        del a, b, vals
        gc.collect()
    assert pos == n.sum()
    return *z, n


class Select(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.emb = nn.Embedding(512, 8)
        self.body = nn.Sequential(nn.Linear(width + 8, 80), nn.BatchNorm1d(80), nn.SiLU(), nn.Dropout(0.23))
        self.pool = nn.Linear(80, 24)
        self.gate = nn.Linear(48, 80)
        self.head = nn.Sequential(nn.Linear(80, 40), nn.SiLU(), nn.Dropout(0.12), nn.Linear(40, 3))

    def forward(self, x, c, a, g, n):
        h = self.body(torch.cat([x, self.emb(c)], 1))
        v = self.pool(h)
        mean = total(v, g, n) / n[:, None]
        var = total((v - mean[g]).square(), g, n) / n[:, None]
        y = h * (1 + self.gate(torch.cat([mean, var], 1)).tanh()[g])
        return (a[:, None] + self.head(y)).clamp(-6, 6)


def sums(w, k):
    z = torch.ones_like(w)
    e = [z[:, 0]]
    for _ in range(k):
        a = (w * z).cumsum(1)
        e.append(a[:, -1])
        z = fn.pad(a[:, :-1], (1, 0))
    return torch.stack(e, 1)


def inclusion(logit, truth, g, n, k):
    w = logit.double().exp()
    pos = truth > 0
    y = pos.double()
    m = total(y[:, None], g, n).flatten().long()
    col = torch.arange(len(w)) - (n.cumsum(0) - n)[g]
    matrix = w.new_zeros((len(n), int(n.max()), 2))
    matrix[g, col] = torch.stack((w, w * (1 - y)), 1)
    e = sums(matrix.transpose(1, 2).reshape(len(n) * 2, -1), k).reshape(len(n), 2, k + 1)
    yes = total((logit * y)[:, None], g, n).flatten()
    yes = yes + e[torch.arange(len(n)), 1, (k - m).clamp(min=0)].clamp(min=1e-70).log()
    no = e[:, 0, k].clamp(min=1e-70).log()
    ok = (m <= k) & (n > k) & (m > 0)
    return (((no - yes) * ok) / m.clamp(min=1)).mean().float()


def loss(logit, y, g, n):
    lp = logit - total(logit.exp(), g, n).log()[g]
    ce = -(lp * y[:, None]).sum(0) / len(n)
    return 0.44 * ce[0] + 0.31 * inclusion(logit[:, 1], y, g, n, 10) + 0.25 * inclusion(logit[:, 2], y, g, n, 4)


def fit(train, seed, epochs):
    x, c, a, y, n = train
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Select(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.025)
    for it in range(epochs):
        model.train()
        for par in opt.param_groups:
            par['lr'] = 0.0045 * max(0.26, 1 - 0.115 * it)
        for r, g, h in batches(n, rng):
            opt.zero_grad(set_to_none=True)
            z = loss(model(x[r], c[r], a[r], g, h), y[r], g, h)
            assert torch.isfinite(z)
            z.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if it + 1 in [2, 8]:
            yield model.eval(), it + 1


@torch.no_grad()
def predict(model, data):
    x, c, a, _, n = data
    return torch.cat([model(x[r], c[r], a[r], g, h) for r, g, h in batches(n)]).numpy()


def run(d, seeds):
    start = monotonic()
    stats = {}
    train = load(train_days(d), stats)
    print('sample', d, train[0].shape, flush=True)
    test = load(days(d), stats) if d < 5 else None
    acc = {}
    for i in range(seeds):
        for model, e in fit(train, 1723 + 41 * i, 8):
            if test is None:
                v = np.concatenate([predict(model, pack(k, stats)) for k in days(d)])
            else:
                v = predict(model, test)
            if e not in acc:
                acc[e] = np.zeros_like(v)
            acc[e] += v / seeds
            print(d, i, e, round(monotonic() - start, 1), flush=True)
    del train, test
    gc.collect()
    np.savez(seventh / f'shortlist_{d}.npz', **{str(k): v for k, v in acc.items()})


if __name__ == '__main__':
    for d in map(int, sys.argv[1:]):
        run(d, 3)

import argparse
import gc
import resource
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from torch import nn

from choice import models
from compare import mix, normal, rows
from metric import evaluate, ideal, sizes
from prepare import cache
from train import dataset, splits

folder = cache / 'v2' / 'net'
block = 'slim+idf+semantic+local'
groups = ('batch_gap roundness duplicate_p cat_delta cat_share cat_freq since_view new_since '
          'revisit budget_delta budget_match p_high p_resid density age_density dominated '
          'cheaper fresher familiar p_cost p_age p_budget')
text = ('first start span exact_run phrase partial bag soft_min rare rarest precision '
        'rank num_diff num_extra model accessory defect condition used authenticity audience symbols')
columns = {'group': ['g_' + c for c in groups.split()], 'text': ['w_' + c for c in text.split()]}


def extra_data(day, extra):
    if day < 4:
        extra = ['exposure' if key == 'sparse' else key for key in extra]
    a = [pd.read_parquet(folder.parent / name / f'{day}.parquet', columns=columns.get(name))
         for name in extra]
    data = pd.concat(a, axis=1)
    if day < 5:
        labels = pd.read_parquet(cache / f'day_{day}.parquet', columns=['search_id', 'target'])
        n = sizes(labels.search_id)
        keep = np.repeat(ideal(labels.target.to_numpy(), n) > 0, n)
        data = data.loc[keep].reset_index(drop=True)
    return data


def features(frame, n):
    starts = np.cumsum(n) - n
    p = frame.pctr
    x = {c: frame[c] for c in frame if c != 'category'}
    x['log_p'] = np.log(p.clip(lower=.0001))
    x['zero'] = frame.price == 0
    x['seen'] = frame.user_item_views_7d > 0
    x['match'] = frame.txt_cover == 1
    x['short'] = frame.txt_tlen - frame.txt_qlen
    x['budget'] = np.exp(-frame.hist_close * 2)
    x['price_center'] = frame.cost_med.abs()
    x['median_diff'] = frame.cost_med.abs() - frame.hist_close
    if 'cross' in x:
        c = x['cross']
        by = c.groupby(np.repeat(np.arange(len(n)), n))
        x['cross_rank'] = by.rank(pct=True)
        x['cross_dist'] = c - by.transform('max')
        x['cross_p'] = x['cross_rank'] * x['prob_rank']
        x['cross_rel'] = (c - by.transform('mean')) / by.transform('std').clip(lower=.1)
    for name in ['prob_rank', 'sem_rank', 'txt_tri_rank', 'cost_rank', 'fresh_rank', 'hist_rank']:
        x[name + '_tail'] = np.log(.015 + 1 - x[name]) - np.log(.015 + x[name])
    for name in ['log_p', 'txt_tlen', 'sem_cos', 'txt_tri', 'local_mean', 'cost_med', 'hist_close']:
        values = x[name].to_numpy()
        center = np.add.reduceat(values, starts) / n
        delta = values - np.repeat(center, n)
        spread = np.sqrt(np.add.reduceat(delta**2, starts) / n)
        x[name + '_rel'] = delta / np.repeat(spread.clip(min=.005), n)
        x[name + '_spread'] = np.repeat(spread, n)
    return pd.DataFrame(x, copy=False)


def matrix(frame, n, stats):
    x = features(frame, n)
    if stats:
        assert list(x) == list(stats)
    z = np.empty(x.shape, dtype=np.float32)
    for i, name in enumerate(x):
        a = x[name].to_numpy(dtype=np.float32)
        if name not in stats:
            stats[name] = bool(np.nanmax(np.abs(a)) > 8), None
        smooth, scale = stats[name]
        if smooth:
            a = np.arcsinh(a)
        if scale is None:
            scale = np.nanmean(a), max(np.nanstd(a), .005)
            stats[name] = smooth, scale
        center, width = scale
        z[:, i] = np.nan_to_num((a - center) / width).clip(-5, 5)
    return torch.from_numpy(z)


def load(days, end, stats, extra):
    x, df, n = dataset(days, end, block)
    if extra:
        plus = pd.concat([extra_data(day, extra) for day in days], ignore_index=True)
        assert x.index.equals(plus.index)
        x = pd.concat([x, plus], axis=1)
    return matrix(x, n, stats), df, n


def validation(end, day, stats, extra):
    df, lengths = rows(end, day)
    if day < 5:
        x, valid, _ = load([day], end, stats, extra)
        assert df.equals(valid)
    else:
        x = torch.empty((len(df), len(stats)))
        start = 0
        for d in range(8, 13):
            batch, valid, _ = load([d], end, stats, extra)
            stop = start + len(batch)
            assert df.iloc[start:stop].reset_index(drop=True).equals(valid)
            x[start:stop] = batch
            start = stop
            del batch, valid
        assert start == len(df)
    return x, df, lengths


def batches(n, order, count=192):
    starts = n.cumsum() - n
    for i in range(0, len(n), count):
        batch = order[i:i+count]
        lengths = n[batch]
        g = np.repeat(np.arange(len(batch)), lengths)
        pos = np.arange(len(g)) + (starts[batch] - lengths.cumsum() + lengths)[g]
        yield torch.from_numpy(pos), torch.from_numpy(g), torch.from_numpy(lengths.astype(np.float32))


class Context(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, 64), nn.BatchNorm1d(64), nn.SiLU())
        self.gate = nn.Sequential(nn.Linear(64, 64), nn.Sigmoid())
        self.classify = nn.Sequential(nn.Dropout(.25), nn.Linear(64, 32), nn.SiLU(), nn.Dropout(.15), nn.Linear(32, 1))

    def forward(self, x, group, n):
        h = self.encode(x)
        center = h.new_zeros((len(n), h.shape[1])).index_add_(0, group, h) / n[:, None]
        gated = h * (1 + self.gate(center)[group])
        return self.classify(gated).flatten().clamp(-12, 12)


class Pool(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, 64), nn.BatchNorm1d(64), nn.SiLU())
        self.importance = nn.Linear(64, 1)
        self.relative = nn.Sequential(nn.Linear(64, 32), nn.BatchNorm1d(32), nn.SiLU())
        self.score = nn.Sequential(nn.Dropout(.25), nn.Linear(96, 32), nn.SiLU(), nn.Dropout(.1), nn.Linear(32, 1))

    def forward(self, x, group, n):
        h = self.encoder(x)
        weights = self.importance(h).clamp(-6, 6).exp()
        pooled = h.new_zeros((len(n), 64)).index_add_(0, group, h * weights)
        total = h.new_zeros((len(n), 1)).index_add_(0, group, weights)
        rel = self.relative(h - (pooled / total)[group])
        return self.score(torch.cat((h, rel), 1)).flatten().clamp(-12, 12)


def order_loss(scores, target, group, n, kind):
    start = n.long().cumsum(0) - n.long()
    pos = torch.nonzero(target > 0).flatten()
    offset = torch.arange(int(n.max()))
    idx = start[group[pos], None] + offset
    mask = offset < n[group[pos], None]
    idx = idx.clamp(max=len(scores)-1)
    if kind == 'mle':
        order = target + .001 * torch.rand_like(target)
        logits = scores[idx].masked_fill(~mask | (order[idx] > order[pos, None]), -torch.inf)
        return ((logits.logsumexp(1) - scores[pos]) * target[pos]).sum() / len(n)
    gain = (target[pos, None] - target[idx]).clamp(min=0) * mask
    if kind == 'lambda':
        order = torch.argsort(group * 32 - scores.detach())
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order)) - start[group[order]]
        discount = (rank < 10) / torch.log2(2. + rank)
        gain = gain * (discount[pos, None] - discount[idx]).abs()
    weight = gain / n[group[pos], None]
    diff = scores[idx] - scores[pos, None]
    return (weight * nn.functional.softplus(diff)).sum() / len(n)


def objective(scores, target, group, n, kind):
    if kind in ('ranknet', 'lambda', 'mle'):
        return order_loss(scores, target, group, n, kind)
    positive = target > 0
    if kind in ('pair', 'pool'):
        negative = scores.exp().masked_fill(positive, 0)
        sums = scores.new_zeros(len(n)).index_add_(0, group, negative)
        terms = torch.log1p(sums[group] * (-scores).exp())
    else:
        sums = scores.new_zeros(len(n)).index_add_(0, group, scores.exp())
        terms = sums.log()[group] - scores
    if kind == 'joint':
        extra = nn.functional.binary_cross_entropy_with_logits(scores - 3, target, reduction='sum')
        return (extra + (target * terms).sum()) / len(n)
    return (target * terms).sum() / len(n)


def fit(x, y, n, v, m, seed, kind, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = (Pool if kind == 'pool' else Context)(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    target = torch.tensor(y / np.repeat(ideal(y, n), n), dtype=torch.float32)
    val = list(batches(m, np.arange(len(m))))
    for epoch in range(1, max(steps) + 1):
        model.train()
        for row, group, counts in batches(n, rng.permutation(len(n))):
            scores = model(x.index_select(0, row), group, counts)
            loss = objective(scores, target[row], group, counts, kind)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in steps:
            model.eval()
            with torch.no_grad():
                pred = torch.cat([model(v.index_select(0, row), group, counts) for row, group, counts in val])
                yield epoch, pred.numpy()


def run(end, day, seeds, kinds, steps, extra):
    stats = {}
    x, tr, n = load(range(end+1), end, stats, extra)
    y = tr.target.to_numpy()
    del tr
    v, df, m = validation(end, day, stats, extra)
    if day < 5:
        base = mix(end, day, models) / 3
        labels = df.target.to_numpy()
        print('base', end, day, evaluate(labels, m, base).mean())
    path = folder / f'{end}_{day}.npz'
    preds = {}
    if path.exists():
        with np.load(path) as old:
            preds.update(old)
    for kind in kinds:
        for seed in seeds:
            t = time.monotonic()
            for step, pred in fit(x, y, n, v, m, seed, kind, steps):
                assert np.isfinite(pred).all()
                tag = '_'.join([kind, *extra, str(seed), str(step)])
                preds[tag] = pred
                if day < 5:
                    solo = evaluate(labels, m, pred).mean()
                    both = evaluate(labels, m, base * 2 + normal(pred, m)).mean()
                    print(end, day, tag, round(solo, 7), round(both, 7), round(time.monotonic()-t, 2))
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp, **preds)
            tmp.replace(path)
            print('saved', path, 'peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2))


if __name__ == '__main__':
    torch.set_num_interop_threads(1)
    pa.set_io_thread_count(1)
    folder.mkdir(exist_ok=True, parents=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=splits)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--threads', type=int, choices=[1, 2], default=2)
    parser.add_argument('--kinds', nargs='+', choices=['list', 'pair', 'pool', 'joint', 'ranknet', 'lambda', 'mle'], default=['pair'])
    parser.add_argument('--extra', nargs='+', default=[])
    parser.add_argument('--steps', nargs='+', type=int, default=[3, 5, 7, 9])
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    pa.set_cpu_count(args.threads)
    for end, day in splits[args.stage]:
        run(end, day, args.seeds, args.kinds, args.steps, args.extra)
        gc.collect()

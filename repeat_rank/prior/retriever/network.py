import gc
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from finish.choice import read, batches

folder = Path('.cache/seventh/retriever')
folder.mkdir(exist_ok=True, parents=True)


def ticket(values, mask, temperature):
    with torch.no_grad():
        raw = values.detach()
        width = mask.sum(1, keepdim=True)
        k = width.clamp(max=10) - .25
        lo = raw.masked_fill(~mask, 99).amin(1, keepdim=True) - 5.
        hi = raw.masked_fill(~mask, -99).amax(1, keepdim=True) + 5.
        for _ in range(11):
            mid = (lo + hi) / 2
            above = (((raw - mid) / temperature).sigmoid() * mask).sum(1, keepdim=True) > k
            lo, hi = torch.where(above, mid, lo), torch.where(above, hi, mid)
        shift = .5 * (lo + hi)
        r = ((raw - shift) / temperature).sigmoid() * mask
        w = r * (1 - r)
        w = w / w.sum(1, keepdim=True).clamp(min=1.e-5)
    delta = (w * (values - raw)).sum(1, keepdim=True)
    return ((values - shift - delta) / temperature).sigmoid() * mask


class Recall(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.cat = nn.Embedding(512, 8)
        self.row = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(.23))
        self.pool = nn.Linear(64, 16)
        self.init = nn.Sequential(nn.Linear(64, 24), nn.SiLU(), nn.Linear(24, 1))
        self.context = nn.Sequential(nn.Linear(56, 48), nn.SiLU(), nn.Dropout(.13), nn.Linear(48, 64), nn.Tanh())
        self.tweak = nn.Sequential(nn.Linear(88, 52), nn.SiLU(), nn.Dropout(.21), nn.Linear(52, 4))
        self.sensitivity = nn.Linear(56, 8)

    def forward(self, x, cat, a, mask):
        v = self.row(x)
        p = self.pool(v)
        z = self.init(v).squeeze(2) + a[:, :, 0]
        w = ticket(z.detach(), mask, .35)
        rim = w * (1 - w)
        def mean(h):
            return (p * h[:, :, None]).sum(1) / h.sum(1, keepdim=True).clamp(min=1.e-4)
        boundary = mean(rim)
        all_items = mean(mask)
        selected = mean(w)
        profile = torch.cat((self.cat(cat), all_items, selected - all_items, boundary - all_items), 1)
        context = self.context(profile)
        relevance = (self.sensitivity(profile).tanh()[:, None] * a).sum(2)
        contrast = torch.cat((v * (1 + context[:, None]), p - boundary[:, None], a), 2)
        primary, focus, tail, multi = self.tweak(contrast).unbind(2)
        raw = z + .55 * primary + .14 * relevance
        return raw, z + focus, z + tail, z + multi, z


def loss(outputs, mask, y, temp):
    raw, focus, tail, multi, baseline = outputs
    u, events = y.unbind(2)
    def ce(z, weights, restrict=mask):
        return -(z.masked_fill(~restrict, -1.e3).log_softmax(1) * weights).sum(1)
    cover = ticket(focus, mask, temp)
    utility = (u * (1 - cover)).sum(1)
    priority = ticket(baseline.detach(), mask, .3)
    difficult = mask & (priority < .8)
    outside = ce(tail, u * difficult, difficult)
    hard = mask & ((priority > .1) | (events > 0))
    inside = ce(focus, u, hard)
    q = events / events.sum(1, keepdim=True).clamp(min=1.)
    return (ce(raw, u) + .4 * inside + .45 * outside + .3 * ce(multi, q) + 1.15 * utility).mean()


@torch.no_grad()
def predict(net, data):
    net.eval()
    pred = torch.empty((len(data[0]), 5))
    for idx, x, c, a, mask, _ in batches(data):
        values = torch.stack(net(x, c, a, mask), 2)
        pred[idx[mask]] = values[mask]
    return pred.numpy()


def fit(train, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Recall(train[0][0].shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=.0036, weight_decay=.055)
    snapshots = []
    for epoch in range(1, 7):
        net.train()
        streams = [iter(batches(ds, rng)) for ds in train]
        opt.param_groups[0]['lr'] = .0036 * (1 - (epoch - 1) * .14)
        while streams:
            i = rng.integers(len(streams))
            try:
                _, x, c, a, mask, y = next(streams[i])
            except StopIteration:
                streams.pop(i)
                continue
            opt.zero_grad(set_to_none=True)
            z = net(x, c, a, mask)
            objective = loss(z, mask, y * mask[:, :, None], .52 - .045 * epoch)
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        if epoch in (2, 4, 6):
            snapshots.append({k: w.clone() for k, w in net.state_dict().items()})
    return net, snapshots


def ensemble(day):
    stats = {}
    train = [read(i, stats) for i in range(min(5, day - 1))]
    held = read(day, stats) if day < 5 else None
    acc = []
    print('loaded', day, flush=True)
    for j in range(6):
        seed = 9371 + j * 345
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
        print('day', day, 'seed', seed, flush=True)
    left, right = np.mean(acc[:3], 0), np.mean(acc[3:], 0)
    np.save(folder / f'recall_6_{day}.npy', (left + right) * .5)


if __name__ == '__main__':
    for d in map(int, sys.argv[1:]):
        ensemble(d)
        gc.collect()

import gc
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from final_rank.foundation.common import active
from leader.common import folder, indices
from learner.model import read as load
from prepare import cache
from ranking import test_days


def read(day, position=None, prior=None):
    (x, a, y, context), n = load(day, prior)
    if position is None:
        position = y[:, 2].numpy()
    ix = indices(n, position, 12)
    full = y[:, 1].numpy()
    contact = np.zeros(len(full), 'f')
    if day < 5:
        contact = (active(day).target.to_numpy() == 3).astype('f')
    counts = np.add.reduceat(full, n.cumsum() - n)
    targets = torch.stack([y[ix, 0], y[ix, 1], torch.from_numpy(contact[ix]),
                           torch.from_numpy(full[ix] * (counts[:, None] == 1))], 2)
    return x[ix], a[ix], context, torch.from_numpy(np.arange(12) < n[:, None]), targets


def stack(parts):
    return tuple(torch.cat(group, 0) for group in zip(*parts))


class Duel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, 48), nn.LayerNorm(48), nn.SiLU(),
                                    nn.Dropout(.26), nn.Linear(48, 24))
        self.cat = nn.Embedding(512, 7)
        self.gate = nn.Sequential(nn.Linear(18 + 24, 32), nn.SiLU(), nn.Dropout(.2), nn.Linear(32, 24))
        self.single = nn.Sequential(nn.Linear(24 + 6, 24), nn.SiLU(), nn.Dropout(.2), nn.Linear(24, 5))
        self.duel = nn.Sequential(nn.Linear(3 * 30 + 18, 32), nn.SiLU(), nn.Dropout(.22), nn.Linear(32, 3))

    def forward(self, x, a, c, valid):
        s = self.encode(x)
        ctx = torch.cat((self.cat(c[:, 0].long()), c[:, 1:]), dim=1)
        mean = (s * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True)
        gate = self.gate(torch.cat((ctx, mean), dim=1)).tanh()
        core = a[:, :, 1:7]
        z = torch.cat((s * (1 + gate[:, None]), core), dim=2)
        delta = z - z[:, :1]
        both = torch.cat((delta, delta.abs(), z * z[:, :1], ctx[:, None].expand(-1, z.size(1), -1)), dim=2)
        arm = self.duel(both)
        point = self.single(z)
        baseline = (core * x.new_tensor([.22, .18, .06, .04, .075, .14])).sum(2)
        score = point[:, :, :4] + baseline[:, :, None]
        advantage = score[:, :, :3] - score[:, :1, :3] + arm - arm[:, :1]
        return torch.cat((score, advantage, point[:, :, 4:]), dim=2)


def loss(h, a, valid, target):
    gain, click, contact, solo = target.unbind(2)
    prior = a[:, :, 0].clamp(-3, 3)
    margin = prior - prior[:, :1]
    loc = torch.arange(h.size(1))[None]
    top = valid & (loc < 5)
    broad = valid & (loc < 10)
    factor = .25 + .8 * torch.rand(len(h), 1)
    base = factor * .53 * prior

    def choose(j, label, subset):
        logits = (h[:, :, j] + base).masked_fill(~subset, -1.e3)
        return -(logits.log_softmax(1) * label * subset).sum(1).mean()

    def versus(j, label):
        diff = label - label[:, :1]
        logits = h[:, :, j] + .55 * factor * margin
        weight = (top.float() + .18) * valid * diff.abs()
        return (fn.softplus(-logits * diff.sign()) * weight).sum() / weight.sum().clamp(min=1)

    distill = fn.smooth_l1_loss(h[:, :, 7], prior, reduction='none')
    return (choose(0, gain, top) + .55 * choose(0, gain, broad)
            + .45 * choose(1, click + 2 * solo, top) + .6 * choose(2, gain + 6 * contact, broad)
            + .35 * choose(3, click, valid) + .45 * (distill * valid).sum() / valid.sum()
            + .64 * versus(4, gain) + .38 * versus(5, click + 2 * solo) + .26 * versus(6, gain + 5 * contact))


def fit(data, test, seed):
    torch.manual_seed(seed)
    net = Duel(data[0].size(2))
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.15)
    out = []
    for epoch in range(6):
        net.train()
        opt.param_groups[0]['lr'] = .003 * (1 - epoch * .14)
        for ii in torch.randperm(len(data[0])).split(192):
            x, a, c, valid, y = (v[ii] for v in data)
            r = torch.rand(len(ii), 12)
            r = r * 2.5 + torch.arange(12)
            r[:, 0] = torch.where(torch.rand(len(ii)) < .65, -1., r[:, 0])
            ix = torch.argsort(r + ~valid * 100, dim=1)
            rows = torch.arange(len(ii))[:, None]
            x, a, y = x[rows, ix], a[rows, ix], y[rows, ix]
            opt.zero_grad(set_to_none=True)
            objective = loss(net(x, a, c, valid), a, valid, y)
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        if epoch in (1, 3, 5):
            net.eval()
            with torch.no_grad():
                blocks = [net(*(v[ii] for v in test[:-1]))[:, :5] for ii in torch.arange(len(test[0])).split(256)]
                out.append(torch.cat(blocks))
    return torch.stack(out).mean(0).numpy()


def train(day, start, count):
    position = np.load(folder / f'base_{day}.npy')
    data = stack([read(i) for i in range(min(5, day - 1))])
    if day < 5:
        test = read(day, position)
    else:
        prior = np.load(cache / 'step5/new_8.npy')
        offset = 0
        parts = []
        for d in test_days:
            size = len(np.load(cache / f'sixth/prices/{d}.npy'))
            sl = slice(offset, offset + size)
            parts.append(read(d, position[sl], prior[sl]))
            offset += size
        assert offset == len(position)
        test = stack(parts)
    for k in range(start, start + count):
        v = fit(data, test, 9371 + 137 * k)
        assert np.isfinite(v).all()
        np.save(folder / f'duel_{k}_{day}.npy', v)
        print(day, k, round(time.monotonic() - started, 1), flush=True)


if __name__ == '__main__':
    started = time.monotonic()
    for d in map(int, sys.argv[3:]):
        train(d, int(sys.argv[1]), int(sys.argv[2]))
        gc.collect()

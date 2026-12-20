import gc
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from final_rank.foundation.common import active
from learner.model import batches, read as load
from prepare import cache
from ranking import test_days

folder = cache / 'thirteenth'
discount = torch.tensor([1 / np.log2(i + 2) for i in range(5)], dtype=torch.float)


def read(day, prior=None):
    (x, a, y, context), n = load(day, prior)
    contact = torch.zeros(len(y))
    if day < 5:
        contact = torch.from_numpy((active(day).target.to_numpy() == 3).astype('f'))
    return (x, a, torch.cat([y, contact[:, None]], 1), context), n


def allocation(scores, valid):
    n = valid.sum(1, keepdim=True)
    slots = torch.arange(5) < n
    cap = torch.cat((slots.float(), (n - 5).clamp(min=0)), 1)
    mass = torch.cat((scores.clamp(-10, 10).exp(), torch.ones_like(scores[:, :, :1])), 2)
    mass = mass * valid[:, :, None]
    for _ in range(5):
        mass = mass * (cap / mass.sum(1).clamp(min=1.e-6))[:, None]
        mass = mass / mass.sum(2, keepdim=True).clamp(min=1.e-6)
    return mass[:, :, :5]


class Lineup(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.cat = nn.Embedding(512, 8)
        self.encode = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU(),
                                    nn.Dropout(.23), nn.Linear(64, 32))
        self.gate = nn.Sequential(nn.Linear(19, 32), nn.SiLU(), nn.Linear(32, 32))
        self.ballot = nn.Linear(32, 4)
        self.pool = nn.Linear(32, 8)
        self.rank = nn.Sequential(nn.Linear(32 + 32 + 8 + 19, 40), nn.SiLU(), nn.Dropout(.18),
                                  nn.Linear(40, 24), nn.SiLU(), nn.Linear(24, 10))

    def forward(self, x, a, c, valid, strength):
        ctx = torch.cat([self.cat(c[:, 0].long()), c[:, 1:]], 1)
        z = self.encode(x) * (1 + self.gate(ctx).tanh()[:, None])
        gain, expected, deep, attention = self.ballot(z).unbind(2)
        prior, ctr, text, cost, age, budget, seen, place = a.unbind(2)
        basic = .32 * ctr + .19 * text + .065 * cost + .05 * age + .05 * budget + .12 * seen
        recall = basic + gain + .5 * prior * strength
        contrast = torch.stack([attention, recall, deep - .35 * place, seen + .2 * text], 1)
        weight = contrast.masked_fill(~valid[:, None], -1.e3).softmax(2)
        pooled = (weight @ self.pool(z)).flatten(1)
        signal = torch.cat((pooled, ctx), 1)[:, None].expand(-1, x.size(1), -1)
        local = torch.cat((a[:, :, 1:7], recall[:, :, None], (strength * place)[:, :, None]), 2)
        head = self.rank(torch.cat([z, signal, local], 2))
        value, click, deal, front, absent = head[:, :, :5].unbind(2)
        price = basic + .25 * gain
        score = .6 * recall + .4 * price + value
        slot = score[:, :, None] * (1. + 1.1 * discount) + .4 * head[:, :, 5:]
        return torch.cat((torch.stack((recall, score, price + click, price + deal, basic + front,
                                        basic + deep, basic + absent, expected), 2), slot), 2)


def loss(h, y, mask, method):
    gain, click, pos, contact = y.unbind(2)
    gain = gain * mask
    click = click * mask
    top = mask & (pos <= 8)
    tail = mask & (pos > 5)
    missed = (gain * top).sum(1, keepdim=True) == 0
    solo = click.sum(1, keepdim=True) == 1
    recall, score, action, deal, front, deep, absent, expected = h[:, :, :8].unbind(2)

    def ce(v, target, valid=mask):
        prob = v.masked_fill(~valid, -1.e3).log_softmax(1)
        return -(prob * target * valid).sum(1).mean()

    slots = h[:, :, 8:]
    if method == 1:
        available = torch.ones_like(gain)
        picks = []
        for v in slots.unbind(2):
            q = (v + available.clamp(min=.0001).log()).masked_fill(~mask, -1.e3).softmax(1)
            picks.append(q)
            available = available * (1 - q)
        mass = torch.stack(picks, 2)
    else:
        mass = allocation(slots, mask)
    dcg = ((mass * discount).sum(2) * gain).sum(1)
    coverage = -(mass.sum(2).clamp(min=1.e-6).log() * gain).sum(1)
    aux = fn.smooth_l1_loss(expected[mask], -torch.log(pos[mask] / 10).clip(-2, 2))
    return (ce(recall, gain) + ce(score, gain) + .55 * ce(front, gain, top)
            + .35 * ce(action, click * (.3 + solo)) + .4 * ce(deal, gain * (.5 + 2 * contact))
            + .45 * ce(deep, gain, tail) + .3 * ce(absent, gain * (.25 + missed), tail)
            + .45 * aux + .6 * coverage.mean() - 1.35 * dcg.mean())


def fit(data, seed, method):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Lineup(data[0][0][0].size(1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0035, weight_decay=.15)
    states = []
    for epoch in range(5):
        net.train()
        optimizer.param_groups[0]['lr'] = .0035 * (1 - .16 * epoch)
        streams = [iter(batches(ds, rng)) for ds in data]
        while streams:
            i = rng.integers(len(streams))
            try:
                _, x, a, c, valid, y = next(streams[i])
            except StopIteration:
                streams.pop(i)
                continue
            strength = torch.rand(len(x), 1) * 1.2 if method < 2 else 0.
            optimizer.zero_grad(set_to_none=True)
            objective = loss(net(x, a, c, valid, strength), y, valid, method)
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
        if epoch in (1, 3, 4):
            states.append({k: w.clone() for k, w in net.state_dict().items()})
    return net, states


@torch.no_grad()
def predict(net, states, ds, method):
    net.eval()
    out = torch.zeros((len(ds[0][0]), 16))
    for state in states:
        net.load_state_dict(state)
        for ix, x, a, c, valid, _ in batches(ds):
            h = net(x, a, c, valid, .7 if method < 2 else 0.)
            mass = allocation(h[:, :, 8:], valid)
            top = mass.sum(2)
            utility = (mass * discount).sum(2)
            gap = h[:, :, 8] - h[:, :, -1]
            pred = torch.cat((h, torch.stack((top, utility, gap), 2)), 2)
            out[ix[valid]] += pred[valid]
    return (out / len(states)).numpy().astype('f2')


def train(day, start, count):
    data = [read(i) for i in range(min(5, day - 1))]
    held = read(day) if day < 5 else None
    prior = np.load(cache / 'step5/new_8.npy') if day == 8 else None
    for k in range(start, start + count):
        method = k % 3
        net, states = fit(data, 8161 + 97 * k, method)
        blocks = []
        offset = 0
        for d in [day] if day < 5 else test_days:
            size = len(held[0][0]) if held else len(np.load(cache / f'sixth/prices/{d}.npy'))
            ds = held if held else read(d, prior[offset:offset + size])
            blocks.append(predict(net, states, ds, method))
            del ds
            offset += size
        result = np.concatenate(blocks)
        assert np.isfinite(result).all()
        np.save(folder / f'joint_{k}_{day}.npy', result)
        print(day, k, round(time.monotonic() - started, 1), flush=True)


if __name__ == '__main__':
    folder.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    for d in map(int, sys.argv[3:]):
        train(d, int(sys.argv[1]), int(sys.argv[2]))
        gc.collect()

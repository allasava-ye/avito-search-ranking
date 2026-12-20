import gc
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from joint.model import read, batches
from prepare import cache
from ranking import test_days

folder = cache / 'fourteenth'


class Search(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.item = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(.25),
                                  nn.Linear(64, 32), nn.SiLU())
        self.base = nn.Linear(32, 2)
        self.cat = nn.Embedding(512, 8)
        self.values = nn.Linear(32, 10)
        self.pool = nn.Sequential(nn.Linear(19 + 40 + 4, 48), nn.SiLU(), nn.Dropout(.2), nn.Linear(48, 24))
        self.select = nn.Sequential(nn.Linear(32 + 24 + 8, 48), nn.SiLU(), nn.Dropout(.2), nn.Linear(48, 7))
        self.risk = nn.Linear(24, 4)

    def forward(self, x, a, c, valid, head, strength):
        code = self.item(x)
        ctx = torch.cat([self.cat(c[:, 0].long()), c[:, 1:]], 1)
        prior, prob, text, cost, age, budget, seen, place = a.unbind(2)
        offset = .25 * prob + .14 * text + .05 * cost + .05 * age + .05 * budget + .12 * seen
        common, focus = self.base(code).unbind(2)
        raw = offset + common + .35 * strength * prior
        tail = valid & ~head
        top = valid & head
        masked = torch.stack([top, tail, valid, valid], 1)
        logits = torch.stack([raw, raw, focus, seen + text], 1).masked_fill(~masked, -1.e3)
        weights = logits.softmax(2) * masked
        pools = (weights @ self.values(code)).flatten(1)
        hints = torch.stack([top.sum(1).float() / 10, tail.sum(1).float() / 30,
                             (prior * weights[:, 0]).sum(1), (prior * weights[:, 1]).sum(1)], 1)
        state = self.pool(torch.cat([ctx, pools, hints], 1))
        hidden = state[:, None].expand(-1, x.size(1), -1)
        feats = torch.cat([a[:, :, 1:7], raw[:, :, None], (strength * place)[:, :, None]], 2)
        output = self.select(torch.cat([code, hidden, feats], 2))
        return output + raw[:, :, None], self.risk(state)


def objective(result, y, mask, inside, method):
    values, risk = result
    general, front, outside, only, deep, contact, extra = values.unbind(2)
    gain, click, pos, deal = y.unbind(2)
    gain = gain * mask
    click = click * mask
    tail = mask & ~inside
    solo = click.sum(1) == 1
    miss = (click * inside).sum(1) == 0
    more = (click * tail).sum(1) > 0
    far = (click * (pos > 20)).sum(1) > 0
    label = torch.stack((miss, more, solo, far), 1).float()
    aux = fn.binary_cross_entropy_with_logits(risk, label)

    def ce(v, weight, eligible=mask):
        prob = v.masked_fill(~eligible, -1.e3).log_softmax(1)
        return -(prob * weight * eligible).sum(1)

    base = ce(general, gain) + ce(front, gain, inside) + .5 * ce(contact, gain * (.4 + deal * 3))
    hard = ce(outside, gain, tail) * (.2 + miss) + ce(only, gain) * (.25 + solo)
    hard += ce(deep, gain, mask & (pos > 20)) + ce(extra, gain, tail) * (1.1 - miss.float())
    lift = (outside - .3 * general.detach()).masked_fill(~tail, -1.e3)
    margin = fn.softplus(lift.max(1).values[:, None] - front)
    penalty = (margin * gain * inside).sum(1)
    if method == 1:
        base = .55 * base
    if method == 2:
        hard = hard + .45 * penalty
    return (base + hard).mean() + 2.5 * aux


def learn(data, seed):
    torch.manual_seed(2203 + 97 * seed)
    rng = np.random.default_rng(4110 + seed)
    method = seed % 3
    net = Search(data[0][0][0].size(1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.18)
    states = []
    for epoch in range(6):
        net.train()
        optimizer.param_groups[0]['lr'] = .0038 * (1 - .16 * epoch)
        streams = [iter(batches(ds, rng)) for ds in data]
        while streams:
            i = rng.integers(len(streams))
            try:
                _, x, a, c, mask, y = next(streams[i])
            except StopIteration:
                streams.pop(i)
                continue
            cutoff = torch.randint(7, 14, (len(x), 1)) if method else 10
            head = mask & (y[:, :, 2] <= cutoff)
            strength = torch.rand(len(x), 1)
            if method == 1:
                strength *= 0.
            optimizer.zero_grad(set_to_none=True)
            loss = objective(net(x, a, c, mask, head, strength), y, mask, head, method)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
        if epoch in (1, 3, 5):
            states.append({k: w.clone() for k, w in net.state_dict().items()})
    return net, states


@torch.no_grad()
def predict(net, states, ds, position, seed):
    net.eval()
    out = torch.zeros((len(ds[0][0]), 11))
    head = torch.from_numpy(position <= 10)
    for state in states:
        net.load_state_dict(state)
        for ix, x, a, c, mask, _ in batches(ds):
            values, risk = net(x, a, c, mask, head[ix], .55 if seed % 3 != 1 else 0.)
            joined = torch.cat((values, risk[:, None].expand(-1, x.size(1), -1)), 2)
            out[ix[mask]] += joined[mask]
    return (out / len(states)).numpy()


def train(day, start, count):
    data = [read(i) for i in range(min(5, day - 1))]
    held = read(day) if day < 5 else None
    prior = np.load(cache / 'step5/new_8.npy') if day == 8 else None
    position = np.load(folder / f'base_{day}.npy')
    total = np.zeros((len(position), 11), dtype='f')
    for k in range(start, start + count):
        net, states = learn(data, k)
        offset = 0
        for d in [day] if day < 5 else test_days:
            size = len(held[0][0]) if held else len(np.load(cache / f'sixth/prices/{d}.npy'))
            sl = slice(offset, offset + size)
            ds = held if held else read(d, prior[sl])
            total[sl] += predict(net, states, ds, position[sl], k)
            offset += size
            del ds
        assert offset == len(position) and np.isfinite(total).all()
        print(day, k, round(time.monotonic() - started, 1), flush=True)
    np.save(folder / f'net_{start}_{count}_{day}.npy', (total / count).astype('f2'))


if __name__ == '__main__':
    started = time.monotonic()
    for d in map(int, sys.argv[3:]):
        train(d, int(sys.argv[1]), int(sys.argv[2]))
        gc.collect()

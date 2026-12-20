import gc
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from learner.model import batches, read
from prepare import cache

folder = cache / 'ninth/pair9'


class Pairs(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.cat = nn.Embedding(512, 8)
        self.encode = nn.Sequential(nn.Linear(width, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(.23))
        self.pool = nn.Linear(48, 10)
        self.gate = nn.Sequential(nn.Linear(59, 48), nn.SiLU(), nn.Dropout(.22), nn.Linear(48, 48), nn.Tanh())
        self.base = nn.Sequential(nn.Linear(55, 40), nn.SiLU(), nn.Dropout(.23), nn.Linear(40, 4))
        self.project = nn.Sequential(nn.Linear(65, 36), nn.SiLU(), nn.Dropout(.22), nn.Linear(36, 10))

    def forward(self, x, a, c, mask):
        v = self.encode(x)
        p = self.pool(v)
        z, ctr, text, cost, age, budget, seen, prior = a.unbind(-1)
        def mean(m):
            w = m.to(x.dtype) * mask
            return ((w / w.sum(1, keepdim=True).clamp(min=1))[:, :, None] * p).sum(1)
        full = mean(mask)
        inside = mean((prior >= -.18) & (prior <= .85))
        outside = mean(prior < -.65)
        rival = mean((ctr - z).clamp(min=0))
        scene = torch.cat((self.cat(c[:, 0].long()), c[:, 1:], full, inside - full, outside - full, rival - full), 1)
        coded = torch.cat((v * (1 + self.gate(scene)[:, None]), a[:, :, 1:]), -1)
        point, duel, alone, quality = self.base(coded).unbind(2)
        r = self.project(torch.cat((coded, p - inside[:, None]), -1))
        anchor = .2 * ctr + .15 * text + .065 * cost + .05 * age + .05 * budget + .11 * seen
        act = .35 * z + anchor + point
        swap = .35 * prior + anchor + duel
        solo = anchor + .25 * z + alone
        estimate = .6 * prior + quality
        return torch.cat((torch.stack((act, swap, solo, estimate), 2), r), 2)


def loss(h, y, mask):
    val, click, pos = y.unbind(2)
    val = val * mask
    click = click * mask
    point, duel, single, prior, left, right = h[:, :, :6].unbind(2)
    q, k = h[:, :, 6:].chunk(2, 2)
    solo = click.sum(1, keepdim=True) == 1
    edge = mask & (pos >= 4) & (pos <= 12)
    far = mask & (pos > 12)
    target = torch.where(edge, -pos, -1000.)
    j = torch.topk(target, min(9, target.shape[1]), dim=1).indices
    rows = torch.arange(len(mask))[:, None]
    valid = far[:, :, None] & edge[rows, j][:, None]
    diff = val[:, :, None] - val[rows, j][:, None]
    pos_w = diff.clamp(min=0) * valid
    neg_w = (-diff).clamp(min=0) * valid
    focus = (pos >= 19).float()[:, :, None] + .55
    gap = duel[:, :, None] - duel[rows, j][:, None]
    delta = q @ k[rows, j].transpose(1, 2) - k @ q[rows, j].transpose(1, 2)
    bonus = single[:, :, None] - single[rows, j][:, None]
    def risk(margin, weight):
        return ((fn.softplus(-margin) * pos_w + fn.softplus(margin) * neg_w) * weight).sum() / len(mask)
    def ce(x, w):
        return -(x.masked_fill(~mask, -1.e3).log_softmax(1) * w).sum(1).mean()
    pair = risk(gap + .7 * delta, focus) + .65 * risk(bonus + .4 * delta, .2 + solo[:, :, None] * focus)
    corr = .45 * gap.detach() + left[:, :, None] - right[rows, j][:, None]
    regression = (fn.smooth_l1_loss(prior, -torch.log(pos / 10).clip(-2, 2), reduction='none') * mask).sum() / mask.sum()
    return ce(point, val) + .45 * ce(single, (.15 + solo) * click) + .105 * pair + .075 * risk(corr, focus) + .4 * regression


def fit(train, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Pairs(train[0][0][0].shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=.0045, weight_decay=.09)
    saved = []
    for epoch in range(5):
        net.train()
        streams = [iter(batches(ds, rng)) for ds in train]
        opt.param_groups[0]['lr'] = .0045 * (1 - epoch * .17)
        while streams:
            i = rng.integers(len(streams))
            try:
                _, x, a, c, mask, y = next(streams[i])
            except StopIteration:
                streams.pop(i)
                continue
            opt.zero_grad(set_to_none=True)
            objective = loss(net(x, a, c, mask), y, mask)
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        if epoch in (1, 3, 4):
            saved.append({k: w.clone() for k, w in net.state_dict().items()})
    return net, saved


@torch.no_grad()
def predict(net, saved, ds):
    net.eval()
    result = torch.zeros((len(ds[0][0]), 14))
    for state in saved:
        net.load_state_dict(state)
        for ix, x, a, c, mask, _ in batches(ds):
            pred = net(x, a, c, mask)
            result[ix[mask]] += pred[mask]
    return (result / len(saved)).numpy().astype('f2')


def ensemble(day, count):
    train = [read(i) for i in range(min(5, day - 1))]
    held = read(day) if day < 5 else None
    prior = np.load(cache / 'step5/new_8.npy') if day == 8 else None
    print(day, 'loaded', round(time.monotonic() - started, 1), flush=True)
    for k in range(count):
        seed = 13471 + k * 131
        net, saved = fit(train, seed)
        blocks = []
        offset = 0
        for d in [day] if day < 5 else range(8, 13):
            ds = held if held is not None else read(d, prior[offset:offset + len(np.load(cache / f'sixth/prices/{d}.npy'))])
            blocks.append(predict(net, saved, ds))
            offset += len(blocks[-1])
            del ds
        np.save(folder / f'pair_{k}_{day}.npy', np.concatenate(blocks))
        print(day, seed, round(time.monotonic() - started, 1), flush=True)


if __name__ == '__main__':
    folder.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    for d in map(int, sys.argv[2:]):
        ensemble(d, int(sys.argv[1]))
        gc.collect()

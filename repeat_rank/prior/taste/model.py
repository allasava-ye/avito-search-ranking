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

folder = cache / 'eleventh/taste'


def read(day, prior=None):
    (x, a, y, context), n = load(day, prior)
    contact = torch.zeros(len(y))
    if day < 5:
        contact = torch.from_numpy((active(day).target.to_numpy() == 3).astype('f'))
    return (x, a, torch.cat((y, contact[:, None]), 1), context), n


class Choice(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.segment = nn.Embedding(512, 7)
        self.encode = nn.Sequential(nn.Linear(width, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(.23),
                                    nn.Linear(48, 32), nn.SiLU())
        self.keys = nn.Linear(32, 8)
        self.weight = nn.Sequential(nn.Linear(18, 24), nn.SiLU(), nn.Dropout(.12), nn.Linear(24, 8))
        self.mix = nn.Sequential(nn.Linear(18 + 4 * 8, 32), nn.SiLU(), nn.Dropout(.2), nn.Linear(32, 24))
        self.share = nn.Sequential(nn.Linear(32 + 7, 24), nn.SiLU(), nn.Dropout(.2), nn.Linear(24, 10))
        self.labels = nn.Linear(32, 4)

    def forward(self, x, a, c, mask):
        z, ctr, text, cost, age, budget, seen, rank = a.unbind(2)
        row = self.encode(x)
        ctx = torch.cat((self.segment(c[:, 0].long()), c[:, 1:]), 1)
        keys = self.keys(row)
        values = torch.cat((a[:, :, 1:7], keys[:, :, :2]), 2)
        w = self.weight(ctx)
        length = mask.sum(1, keepdim=True).clamp(min=2) - 1

        def others(t):
            valid = t * mask[:, :, None]
            return (valid.sum(1, keepdim=True) - valid) / length[:, :, None]

        def pool(v):
            return others(values * v[:, :, None])

        pop = self.labels(row)
        residual = ctr - .5 * text - .15 * cost - .15 * seen
        anchor = .6 * seen + .2 * budget + .2 * (z - ctr)
        interest = torch.cat((others(keys), pool(residual), pool(anchor), pool(z),
                              ctx[:, None].expand(-1, x.shape[1], -1)), 2)
        beta = self.mix(interest).tanh().reshape(*x.shape[:2], 3, 8)
        utility = (beta * (values + .3 * keys)[:, :, None]).sum(3) * .32
        personal, focus, sale = utility.unbind(2)
        bias = (w[:, None].tanh() * values).sum(2) * .22
        local = self.share(torch.cat((row, a[:, :, 1:]), 2))
        baseline = .22 * ctr + .15 * text + .065 * cost + .045 * age + .05 * budget + .12 * seen + bias
        common = baseline + .45 * z + pop[:, :, 0] + personal
        short = baseline + .25 * z + focus + local[:, :, 0]
        direct = baseline + .4 * z + sale + local[:, :, 1]
        one = baseline + .4 * z + local[:, :, 2]
        extra = local[:, :, 3] + focus
        return torch.stack((common, short, direct, one, extra, pop[:, :, 1], pop[:, :, 2],
                            personal, focus, sale, bias, pop[:, :, 3]), 2)


def loss(h, y, mask):
    gain, click, p, contact = y.unbind(2)
    gain = gain * mask
    click = click * mask
    main, short, direct, solo, extra, prior, interest, _, _, _, _, top = h.unbind(2)
    only = click.sum(1, keepdim=True) == 1
    lead = mask & (p <= 8)

    def ce(score, target, valid):
        return -(score.masked_fill(~valid, -1.e3).log_softmax(1) * target * valid).sum(1).mean()

    def regression(score, target):
        return (fn.smooth_l1_loss(score, target, reduction='none') * mask).sum() / mask.sum()

    weight = torch.where(lead, 1., .25)
    top_gain = gain * (.2 + weight)
    head = ce(short, gain, lead) + .5 * ce(extra + .65 * main.detach(), top_gain, mask)
    allowed = mask & (p <= 5)
    shortlist = ce(top + .6 * main.detach(), gain, allowed)
    return (ce(main, gain, mask) + .9 * head + .45 * shortlist + .35 * ce(solo, (.15 + only) * click, mask)
            + .35 * ce(direct, gain * (.4 + contact), mask)
            + .55 * regression(prior, -torch.log(p / 10).clip(-2, 2)) + .2 * regression(interest, click))


def fit(train, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Choice(train[0][0][0].shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.1)
    saved = []
    for epoch in range(5):
        net.train()
        streams = [iter(batches(ds, rng)) for ds in train]
        opt.param_groups[0]['lr'] = .0038 * (1 - epoch * .17)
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
    result = torch.zeros((len(ds[0][0]), 12))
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
    for k in range(count):
        seed = 16451 + k * 301
        net, saved = fit(train, seed)
        blocks = []
        offset = 0
        for d in [day] if day < 5 else range(8, 13):
            size = len(held[0][0]) if held is not None else len(np.load(cache / f'sixth/prices/{d}.npy'))
            ds = held if held is not None else read(d, prior[offset:offset + size])
            blocks.append(predict(net, saved, ds))
            offset += size
            del ds
        estimates = np.concatenate(blocks)
        assert np.isfinite(estimates).all()
        np.save(folder / f'choice_{k}_{day}.npy', estimates)
        print(day, seed, round(time.monotonic() - started, 1), flush=True)


if __name__ == '__main__':
    folder.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    for d in map(int, sys.argv[2:]):
        ensemble(d, int(sys.argv[1]))
        gc.collect()

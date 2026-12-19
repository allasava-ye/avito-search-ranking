import gc
import sys
import time

import numpy as np
import torch
from groupdata import build, folder, work
from torch import nn

from metric import ideal

torch.set_num_threads(1)
if torch.get_num_interop_threads() > 1:
    torch.set_num_interop_threads(1)


class slates:
    def __init__(self, d):
        build(d)
        info = np.load(work / f'data{d}.npz')
        self.x = torch.from_numpy(info['x'])
        self.c = torch.from_numpy(info['c'].astype('i8'))
        self.p = torch.from_numpy(info['p'])
        self.n, self.y, self.seg = info['n'], info['y'], info['seg']
        self.s = self.n.cumsum() - self.n
        self.k = 1 + np.maximum.reduceat(self.seg, self.s, axis=0)
        self.g = np.repeat(np.arange(len(self.n)), self.n)
        self.idcg = ideal(self.y, self.n).clip(1)
        self.u = torch.tensor(self.y / self.idcg[self.g], dtype=torch.float32)
        self.shape = self.x.shape[1]

    def batches(self, shuffle, limit=128):
        indices = np.arange(len(self.n))
        if shuffle:
            np.random.shuffle(indices)
        for start in range(0, len(indices), limit):
            i = indices[start : start + limit]
            n = self.n[i]
            k = self.k[i]
            g = np.repeat(np.arange(len(i)), n)
            rows = np.arange(len(g)) + (self.s[i] - n.cumsum() + n)[g]
            offs = k.cumsum().reshape(k.shape) - k
            cluster = (self.seg[rows] + offs[g]).ravel()
            query = np.repeat(np.arange(k.size), k.ravel())
            inputs = (
                self.x[rows].float(),
                self.c[rows],
                self.p[rows],
                torch.from_numpy(g),
                torch.from_numpy(cluster),
                torch.from_numpy(query),
                torch.Tensor(n),
            )
            yield inputs, self.u[rows]


def pool(x, index, size):
    return x.new_zeros((size, x.shape[1])).index_add_(0, index, x)


def normalize(x, index, size):
    x = x.clamp(-12.0, 12.0)
    return x - pool(x.exp(), index, size)[index].log()


class nested(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.emb = nn.Embedding(128, 8)
        self.encoder = nn.Sequential(
            nn.Linear(w + 8, 80),
            nn.BatchNorm1d(80),
            nn.SiLU(),
            nn.Dropout(0.23),
            nn.Linear(80, 40),
            nn.BatchNorm1d(40),
            nn.SiLU(),
        )
        self.keys = nn.Linear(40, 12)
        self.logits = nn.Linear(40, 4)
        self.context = nn.Sequential(nn.Linear(12 * 3 + 3, 32), nn.SiLU(), nn.Dropout(0.12), nn.Linear(32, 13))

    def forward(self, x, c, p, g, b, q, n):
        h = self.encoder(torch.cat([x, self.emb(c)], 1))
        v = self.keys(h)
        logits = self.logits(h) + 0.28 * p[:, None]
        direct = normalize(logits[:, :1], g, len(n))
        size = torch.bincount(b).float()[:, None]
        qmean = pool(v, g, len(n)) / n[:, None]
        feat = torch.cat([v, p[:, None]], 1)
        shared = torch.cat([feat, feat * p[:, None].exp()], 1).repeat_interleave(3, dim=0)
        stats = pool(shared, b, len(q))
        mu = stats[:, :13] / size
        weighted = stats[:, 13:25] / pool(p[:, None].exp().repeat_interleave(3, dim=0), b, len(q))
        z = torch.cat([mu, weighted, mu[:, :12] - qmean[q // 3], size.log(), n[q // 3, None].log()], 1)
        ctx = self.context(z)
        mass = normalize(ctx[:, :1] + size.log() + 0.28 * mu[:, 12:], q, len(n) * 3)
        interaction = (ctx[b, 1:].view(-1, 3, 12) * v[:, None, :]).sum(2) * 0.2
        local = normalize((logits[:, 1:] + interaction).reshape(-1, 1), b, len(q))
        return torch.cat([direct, (mass[b] + local).reshape(-1, 3)], 1)


@torch.no_grad()
def infer(model, held):
    model.eval()
    return torch.cat([model(*inp) for inp, _ in held.batches(False)]).numpy()


def fit(train, held, seed, epochs):
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = nested(train[0].shape)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.035)
    out = []
    for epoch in range(1, epochs + 1):
        model.train()
        iters = [iter(ds.batches(True)) for ds in train]
        for ix in np.random.permutation(
            np.repeat(np.arange(len(train)), [(len(ds.n) + 127) // 128 for ds in train])
        ):
            inp, u = next(iters[ix])
            opt.zero_grad(set_to_none=True)
            lp = model(*inp)
            loss = -(lp.mean(1) * u).sum() / len(inp[-1])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if epoch == epochs // 2:
            opt.param_groups[0]['lr'] *= 0.45
        if epoch in [2, 4, epochs]:
            out.append(np.vstack([infer(model, slates(d) if isinstance(d, int) else d) for d in held]))
    return np.mean(out, axis=0)


def process(day, seeds=3, epochs=6):
    start = time.monotonic()
    for d in [day] if day < 5 else range(8, 13):
        build(d)
        gc.collect()
    train = [slates(k) for k in range(min(day - 1, 5))]
    held = [slates(day)] if day < 5 else list(range(8, 13))
    heads = [fit(train, held, 113 + 37 * i, epochs) for i in range(seeds)]
    role = np.mean(heads, axis=0)[:, 3]
    np.save(folder / f'role_{day}.npy', role)
    print('role', day, round(time.monotonic() - start, 1), flush=True)


if __name__ == '__main__':
    for day in map(int, sys.argv[1:]):
        process(day)
        gc.collect()

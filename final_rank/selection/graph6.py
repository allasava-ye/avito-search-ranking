import gc
import sys
from time import monotonic

import torch
from base6 import active, dayparts, file, history, ideal, np, pd, root, sizes
from peers6 import residual
from torch import nn
from torch.nn import functional as fn

from ranking.network import convert

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def pack(k, stats):
    frame = active(k)
    n = sizes(frame.search_id)
    g = np.repeat(np.arange(len(n), dtype='i4'), n)
    data = pd.concat(
        [pd.read_parquet(root / f'features_{k}.parquet'), pd.read_parquet(root / f'peers_{k}.parquet')], axis=1
    )
    x, c = convert(data, stats)
    assert len(x) == len(frame)
    y = np.zeros(len(x), dtype='f')
    if k < 5:
        y = frame.target.to_numpy(dtype='f')
        y = (y / ideal(y, n)[g]).astype('f')
    t, q, ix = residual(k)
    t = t[ix].astype('f')
    return x, c, torch.from_numpy(t), torch.from_numpy(q), torch.from_numpy(y), n


def minibatches(n, rng=None):
    if rng is None:
        order = np.arange(len(n))
    else:
        order = np.argsort(n + rng.uniform(-2, 2, len(n)))
    starts = np.cumsum(n) - n
    subsets = [order[i : i + 144] for i in range(0, len(order), 144)]
    if rng is not None:
        rng.shuffle(subsets)
    for ids in subsets:
        m = n[ids]
        offsets = m.cumsum() - m
        g = np.repeat(np.arange(len(m)), m)
        i = np.arange(len(g)) - offsets[g]
        row = starts[ids][g] + i
        yield ids, torch.from_numpy(row), torch.from_numpy(g), torch.from_numpy(i), torch.from_numpy(m), int(max(m))


def reduce(x, g, n):
    return x.new_zeros((len(n), x.shape[1])).index_add_(0, g, x) / n[:, None]


def pad(x, g, i, n, w):
    out = x.new_zeros((len(n), w) + x.shape[1:])
    out[g, i] = x
    return out


class Graph(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.category = nn.Embedding(512, 7)
        self.words = nn.Sequential(nn.Dropout(0.23), nn.Linear(96, 18, bias=False))
        self.begin = nn.Sequential(nn.Linear(width + 7, 72), nn.BatchNorm1d(72), nn.SiLU(), nn.Dropout(0.21))
        self.msg = nn.Linear(72, 40)
        self.mix = nn.Sequential(nn.Linear(72 + 36, 80), nn.SiLU(), nn.Dropout(0.15), nn.Linear(80, 48))
        self.finish = nn.Sequential(nn.Linear(72 + 16 + 16 + 16, 64), nn.SiLU(), nn.Dropout(0.16), nn.Linear(64, 3))
        self.context = nn.Linear(72, 16)
        self.style = nn.Sequential(nn.Linear(72, 20), nn.SiLU(), nn.Linear(20, 3))

    def forward(self, x, c, t, q, g, i, n, w):
        h = self.begin(torch.cat((x, self.category(c)), 1))
        mean = reduce(h, g, n)
        summary = self.context(h)
        baseline = reduce(summary, g, n)[g]
        local, blend = self.attention(h, t, q, g, i, n, w)
        raw = self.finish(torch.cat((h, summary - baseline, blend, local), 1))
        return raw * (1.0 + 0.55 * self.style(mean)[g].tanh())

    def attention(self, h, t, q, g, i, n, w):
        f = self.msg(h)
        lookup = pad(f, g, i, n, w)
        aff = lookup[:, :, :12] @ lookup[:, :, 12:24].transpose(1, 2) / 3.46
        view = torch.arange(w)[None, :] < n[:, None]
        valid = view[:, None, :] & ~torch.eye(w, dtype=torch.bool)[None, :, :]
        title = self.words(t * 15.0)
        phrase = self.words(q * 15.0)
        paths = self.mix(torch.cat((h, title * phrase[g], title - phrase[g]), 1))
        vh, vk, value = pad(paths, g, i, n, w).chunk(3, dim=-1)
        aff2 = (vh @ vk.transpose(1, 2)) / 4
        emb = pad(fn.normalize(t, dim=1), g, i, n, w)
        aff2 = aff2 + 6.5 * (emb @ emb.transpose(1, 2))

        def aggregate(logits, v):
            weights = logits.masked_fill(~valid, -1.0e4).softmax(-1) * valid
            result = weights @ v
            return result[g, i]

        return aggregate(aff, lookup[:, :, 24:]), aggregate(aff2, value)


def fixed_set(logits, valid, y):
    mask = y > 0
    count = mask.sum(1)
    limit = min(int(count.max()), 8)
    weights = logits.clip(-5, 5).exp() * valid
    prefix = torch.ones_like(logits)
    sums = []
    for _ in range(limit):
        result = (prefix * weights).cumsum(1)
        sums.append(result[:, -1])
        prefix = fn.pad(result[:, :-1], (1, 0))
    denom = torch.stack(sums, 1)[torch.arange(len(y)), (count - 1).clip(0, limit - 1)]
    term = denom.clip(1.0e-8).log() - (logits.clip(-5, 5) * mask).sum(1)
    return ((term / count.clip(min=1)) * (count <= limit)).mean()


def train_loss(pred, y, g, i, n, w):
    valid = torch.arange(w)[None, :] < n[:, None]
    target = pad(y, g, i, n, w)
    logits = pad(pred.clip(-7, 7), g, i, n, w).masked_fill(~valid[:, :, None], -1.0e4)
    prob = logits.log_softmax(1)
    ce = -(prob * target[:, :, None]).sum(1).mean(0)
    set_loss = fixed_set(logits[:, :, 1], valid, target)
    mass = target.sum(1, keepdim=True)
    obj = prob[:, :, 2].exp() * mass
    brier = ((obj - target).square() * valid).sum(1).mean()
    return ce[0] + 0.38 * ce[1] + 0.83 * set_loss + 0.5 * ce[2] + 2.5 * brier


def predict(net, batch):
    x, c, t, q, _, n = batch
    for ids, r, g, i, m, w in minibatches(n):
        yield net(x[r], c[r], t[r], q[ids], g, i, m, w)


def train(batch, seed, epochs):
    x, c, t, q, y, n = batch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Graph(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0036, weight_decay=0.025)
    saved = []
    for epoch in range(1, epochs + 1):
        for ids, r, g, i, m, w in minibatches(n, rng):
            pred = net(x[r], c[r], t[r], q[ids], g, i, m, w)
            loss = train_loss(pred, y[r], g, i, m, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
        if epoch in {2, 4, epochs - 1, epochs}:
            saved.append({k: v.clone() for k, v in net.state_dict().items()})
    return net.eval(), saved


@torch.inference_mode()
def apply(model, batch):
    net, saved = model
    out = []
    for state in saved:
        net.load_state_dict(state)
        out.append(torch.cat(list(predict(net, batch))).numpy())
    return np.mean(out, axis=0)


def train_data(days, stats):
    counts = [sizes(active(k).search_id) for k in days]
    n = np.concatenate(counts)
    positions = [0] * 5
    output = []
    for k in days:
        part = pack(k, stats)
        if not output:
            for j, data in enumerate(part[:-1]):
                length = len(n) if j == 3 else int(n.sum())
                output.append(data.new_empty((length, *data.shape[1:])))
        for j, data in enumerate(part[:-1]):
            i = positions[j]
            output[j][i : i + len(data)] = data
            positions[j] += len(data)
        del part, data
        gc.collect()
    assert all(len(v) == p for v, p in zip(output, positions))
    return *output, n


def run(d):
    start = monotonic()
    stats = {}
    days = history(d)
    batch = train_data(days, stats)
    gc.collect()
    print('train', d, batch[0].shape, flush=True)
    weights = []
    for seed in [831, 256, 429]:
        weights.append(train(batch, seed, 7 if d < 5 else 5))
        print('fit', d, seed, round(monotonic() - start, 1), flush=True)
    del batch
    gc.collect()
    pieces = []
    for k in dayparts(d):
        test = pack(k, stats)
        pieces.append(np.stack([apply(model, test) for model in weights]))
        del test
        gc.collect()
    output = np.concatenate(pieces, axis=1)
    assert np.isfinite(output).all()
    np.save(file(d, 'semantic'), output)
    print('done', d, output.shape, round(monotonic() - start, 1), flush=True)


if __name__ == '__main__':
    for day in map(int, sys.argv[1:]):
        run(day)

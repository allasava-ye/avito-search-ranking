import os
from argparse import ArgumentParser

os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
import pyarrow as pa
import torch
from torch import nn

from metric import ideal
from prepare import cache
from ranking import models, test_days
from ranking.matrix import features, training


folder = cache / 'ranking/networks'


def convert(frame, stats):
    columns = [k for k in frame if k != 'category']
    if stats:
        assert columns == list(stats)
    x = np.empty((len(frame), len(columns)), dtype='f')
    for j, key in enumerate(columns):
        a = frame[key].to_numpy(dtype='f')
        if key not in stats:
            sample = a[::max(1, len(a) // 50000)]
            sample = sample[np.isfinite(sample)]
            if not len(sample):
                sample = np.array([0.])
            smooth = np.max(np.abs(sample)) > 10
            if smooth:
                sample = np.arcsinh(sample)
            stats[key] = smooth, sample.mean(), max(.08, sample.std())
        smooth, center, width = stats[key]
        if smooth:
            a = np.arcsinh(a)
        x[:, j] = np.nan_to_num((a - center) / width).clip(-5, 5)
    return torch.from_numpy(x), torch.from_numpy(frame.category.to_numpy(dtype='int64'))


def batches(n, rng=None):
    starts = n.cumsum() - n
    order = np.arange(len(n)) if rng is None else rng.permutation(len(n))
    for i in range(0, len(n), 160):
        batch = order[i:i+160]
        lengths = n[batch]
        groups = np.repeat(np.arange(len(batch)), lengths)
        rows = (starts[batch] - lengths.cumsum() + lengths)[groups] + np.arange(len(groups))
        yield torch.from_numpy(rows), torch.from_numpy(groups), torch.from_numpy(lengths)


def total(x, group, n):
    return x.new_zeros((len(n), x.shape[1])).index_add_(0, group, x)


class Ranker(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        self.embedding = nn.Embedding(512, 7)
        self.trunk = nn.Sequential(nn.Linear(width + 7, 80), nn.BatchNorm1d(80), nn.SiLU(), nn.Dropout(.23))
        self.output = nn.Sequential(nn.Linear(80, 40), nn.SiLU(), nn.Dropout(.15), nn.Linear(40, 3))
        self.gate = nn.Sequential(nn.Linear(80, 24), nn.SiLU(), nn.Linear(24, 2))
        self.context = nn.Linear(80, 80)
        self.factor = nn.Linear(width + 7, 80)

    def forward(self, x, category, group, n, y=None):
        data = torch.cat([x, self.embedding(category)], 1)
        z = self.trunk(data)
        context = total(z, group, n) / n[:, None]
        if self.kind == 'bilinear':
            z = z + self.factor(data).tanh() * self.context(context)[group]
        else:
            z = z * (1 + self.context(context).tanh()[group])
        logits = self.output(z).clamp(-12., 12.)
        logp = logits - total(logits.exp(), group, n).log()[group]
        if self.kind == 'bilinear':
            return logp[:, 0] if y is None else -(y * logp[:, 0]).sum() / len(n)
        gates = self.gate(context).log_softmax(1)
        joint = logp[:, :2] + gates[group]
        if y is None:
            return torch.logsumexp(joint, dim=1) * .8 + logp[:, 2] * .2
        multiple = total((y > 0).float()[:, None], group, n).flatten() > 1
        picked = joint.gather(1, multiple.long()[group, None]).flatten()
        return -(y * (.7 * picked + .3 * logp[:, 2])).sum() / len(n)


def fit(x, category, n, y, kind, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Ranker(x.shape[1], kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.025)
    saved = []
    for epoch in range(1, 7):
        for rows, group, lengths in batches(n, rng):
            loss = model(x.index_select(0, rows), category[rows], group, lengths, y[rows])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
        if epoch in (3, 5, 6):
            saved.append({k: v.clone() for k, v in model.state_dict().items()})
    return model.eval(), saved


@torch.inference_mode()
def predict(model, saved, values, n):
    x, category = values
    scores = []
    for weights in saved:
        model.load_state_dict(weights)
        parts = [model(x.index_select(0, rows), category[rows], group, lengths)
                 for rows, group, lengths in batches(n)]
        scores.append(torch.cat(parts).numpy())
    return np.mean(scores, axis=0)


def run(day):
    frame, n, target = training(day)
    stats = {}
    x, category = convert(frame, stats)
    del frame
    y = torch.tensor(target / np.repeat(ideal(target, n), n), dtype=torch.float32)
    fitted = {}
    for kind, seed in models:
        key = f'{kind}{seed}'
        fitted[key] = fit(x, category, n, y, kind, seed)
        print(day, key, flush=True)
    del x, category, y
    parts = {k: [] for k in fitted}
    for d in ([day] if day < 5 else test_days):
        frame, lengths, _ = features(d)
        values = convert(frame, stats)
        del frame
        for key, (model, states) in fitted.items():
            parts[key].append(predict(model, states, values, lengths))
        del values
    scores = {k: np.concatenate(v) for k, v in parts.items()}
    assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in scores.values())
    folder.mkdir(exist_ok=True, parents=True)
    np.savez(folder / f'{day}.npz', **scores)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('days', nargs='+', type=int, choices=[2, 3, 4, 8])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    for day in parser.parse_args().days:
        run(day)

import numpy as np
import torch
from torch import nn

from metric import ideal


def matrix(x, stats=None):
    values = x.drop(columns='category').to_numpy(dtype='float32', copy=True)
    mask = np.abs(values) > 1
    values[mask] = np.sign(values[mask]) * (1 + np.log(np.abs(values[mask])))
    if stats is None:
        mean = np.nanmean(values, axis=0)
        scale = np.nanstd(values, axis=0).clip(min=.02)
        cats = np.sort(x.category.unique())
        stats = mean, scale, cats
    mean, scale, cats = stats
    values -= mean
    values /= scale
    np.nan_to_num(values, copy=False)
    np.clip(values, -5, 5, out=values)
    category = x.category.to_numpy()[:, None] == cats
    return torch.from_numpy(np.column_stack([values, category])), stats


def predict(x, y, n, v, steps, seed):
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, stats = matrix(x)
    v, _ = matrix(v, stats)
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.BatchNorm1d(64),
                          nn.SiLU(), nn.Dropout(.25), nn.Linear(64, 32),
                          nn.SiLU(), nn.Dropout(.15), nn.Linear(32, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    target = torch.tensor(y / np.repeat(ideal(y, n), n), dtype=torch.float32)
    starts = n.cumsum() - n
    for epoch in range(1, steps[-1] + 1):
        model.train()
        order = rng.permutation(len(n))
        for begin in range(0, len(n), 128):
            batch = order[begin:begin + 128]
            lengths = n[batch]
            group = np.repeat(np.arange(len(batch)), lengths)
            offsets = np.arange(len(group)) - np.repeat(lengths.cumsum() - lengths, lengths)
            row = starts[batch][group] + offsets
            scores = model(x[row]).flatten().clamp(-12, 12)
            sums = scores.new_zeros(len(batch)).index_add_(0, torch.from_numpy(group), scores.exp())
            loss = (target[row] * (sums.log()[group] - scores)).sum() / len(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch in steps:
            model.eval()
            with torch.no_grad():
                yield torch.cat([model(part) for part in v.split(8192)]).flatten().numpy()

import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction import FeatureHasher

from final_rank.foundation.common import active, standard
from metric import ideal, sizes
from prepare import cache
from ranking import test_days

folder = cache / 'tenth/intent'
width = 2 ** 18
words = re.compile(r'[a-zа-я]+|\d+')
channels = 'rare attached related broad click rate excess solo tip rank price time local afford fresh demand discount fresh_bid signal repeat'.split()


def attributes(title):
    parts = words.findall(title.lower().replace('ё', 'е').replace('[скрыто]', ''))
    yield 'title'
    for word in parts:
        if len(word) > 1 or word.isdecimal():
            yield word[:5] if len(word) >= 6 and word[0] >= 'а' else word


def encode(day):
    raw = active(day, 'title price pctr item_age_days query')
    n = sizes(raw.search_id)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n), dtype='i4'), n)
    v = FeatureHasher(n_features=width, input_type='string', alternate_sign=False, dtype=np.float32)
    matrix = v.transform(attributes(title) for title in raw.title.fillna('').to_numpy())
    rows = np.repeat(np.arange(len(raw), dtype='i4'), np.diff(matrix.indptr))
    token = matrix.indices
    query = v.transform(attributes(q) for q in raw['query'].iloc[start].fillna('').to_numpy())
    shared = query[group[rows], token].A1 > 0
    return raw, n, start, group, rows, token, shared


def history(day):
    raw, n, start, group, rows, token, shared = encode(day)
    y = raw.target.to_numpy()
    prior = np.load(cache / (f'step6/proxy_{day}.npy' if day < 2 else f'step5/new_{day}.npy'))
    p = np.exp(.7 * standard(prior, n).clip(-4, 4))
    p /= np.add.reduceat(p, start)[group]
    u = y / ideal(y, n)[group]
    expected = p * np.add.reduceat(u, start)[group]
    single = np.add.reduceat(y > 0, start)[group] == 1
    price = np.log1p(raw.price.fillna(0).to_numpy('f'))
    fields = [np.ones(len(y)), y > 0, u, expected, (u - expected) * single, (u - expected) * (y == 3), price]
    return np.array([np.bincount(token, x[rows], minlength=width) for x in fields])


def build(day, hist, score):
    raw, n, start, group, rows, token, shared = encode(day)
    counts, clicks, utility, estimate, alone, contact, cash = hist
    price = np.log1p(raw.price.fillna(0).to_numpy('f'))
    age = np.log1p(raw.item_age_days.fillna(0).to_numpy('f'))
    token_mask = token != FeatureHasher(
        n_features=width, input_type='string', alternate_sign=False).transform([['title']]).indices[0]
    _, j, count = np.unique((group[rows].astype('i8') * width + token), return_inverse=True, return_counts=True)
    loc = count[j]
    obs = counts[token]
    weight = (1 - .85 * shared) * token_mask
    length = np.bincount(rows, weights=weight).clip(1)
    out = []

    def pool(x, w=weight):
        out.append((np.bincount(rows, x * w) / length).astype('f'))

    def others(x):
        return (np.bincount(j, x[rows])[j] - x[rows]) / (loc - 1).clip(1)

    zs = standard(score, n).clip(-4, 4)
    ctr = standard(raw.pctr, n).clip(-4, 4)
    strength = (loc - 1) / (loc + 1)
    pool(np.log1p(obs))
    pool(loc == 1)
    pool(np.log(loc))
    pool(strength * (loc / n[group[rows]]))
    pool((clicks[token] - .07 * obs) / (obs + 50))
    pool((utility[token] - .04 * obs) / (obs + 40))
    pool((utility[token] - estimate[token]) / (obs + 60))
    pool(alone[token] / (obs + 60))
    pool(contact[token] / (obs + 75))
    pool(strength * others(zs))
    pool(strength * (others(price) - price[rows]))
    pool(strength * (others(age) - age[rows]))
    pool(strength * others(ctr))
    pool((cash[token] - price[rows] * obs) / (obs + 20))
    pool(-strength * others(age))
    pool(strength * others(ctr - zs))
    pool(strength * np.tanh(others(price) - price[rows]) * (others(zs) + 1))
    pool(strength * np.tanh(others(age) - age[rows]) * (others(zs) + 1))
    pool((utility[token] - estimate[token]) / (obs + 60), token_mask * (loc == 1))
    pool(strength * (utility[token] - estimate[token]) / (obs + 60))
    assert len(out) == len(channels)
    return np.stack(out, axis=1).astype('f2')


def generate(days):
    folder.mkdir(exist_ok=True, parents=True)
    hist = np.zeros((7, width))
    loaded = 0
    started = time.monotonic()
    for d in sorted(days):
        while loaded < min(5, d - 1):
            hist += history(loaded)
            loaded += 1
            print('history', loaded, round(time.monotonic() - started, 1), flush=True)
        scores = np.load(cache / f'step5/new_{d}.npy')
        blocks = []
        offset = 0
        for day in [d] if d < 5 else test_days:
            size = len(np.load(cache / f'sixth/prices/{day}.npy'))
            blocks.append(build(day, hist, scores[offset:offset + size]))
            offset += size
        assert offset == len(scores)
        np.save(folder / f'attributes_{d}.npy', np.concatenate(blocks))
        print(d, round(time.monotonic() - started, 1), flush=True)


def select(day, n, position, eligible, protected, extended=False, scale=1., shift=0.):
    days = [day] if day < 5 else test_days
    columns = ['category', 'prob_mean', 'prob_std', 'user_logcat_views_7d']
    rows = pd.concat([pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=columns)
                      for d in days], ignore_index=True)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    index = np.arange(len(position))
    model = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = model[np.lexsort((-model, group))[start[group] + position - 1]]
    parts = rows.category.to_numpy()[start] == 10
    hot = (rows.prob_mean.to_numpy()[start] > .15) & ~parts
    other = ~parts & ~hot
    cold = other & (rows.prob_std.to_numpy()[start] < .03)
    history = np.maximum.reduceat(rows.user_logcat_views_7d.fillna(0).to_numpy(), start) > 0
    quiet = ~np.maximum.reduceat(protected, start)
    inside = (position >= 6) & (position <= 10) & ~protected
    signals = np.load(folder / f'attributes_{day}.npy', mmap_mode='r')
    rules = [
        ('attached', parts, .15),
        ('rank', cold, .15),
        ('excess', cold, .3),
        ('local', history, .3),
        ('fresh', hot, .15),
        ('time', quiet, .3)
    ]
    if extended:
        rules.extend([
            ('click', cold, .3),
            ('rate', history, .3),
            ('signal', cold, .15),
            ('fresh_bid', ~history, 0.),
            ('discount', other, 0.)
        ])
    used = n <= 20
    chosen = position.copy()
    for name, mask, threshold in rules:
        token = standard(signals[:, channels.index(name)], n).clip(-4, 4)
        score = base + (-.25 if name == 'signal' else .25) * scale * token
        best = np.maximum.reduceat(np.where(eligible, score, -np.inf), start)
        worst = np.minimum.reduceat(np.where(inside, score, np.inf), start)
        use = mask & ~used & (best - worst > threshold + shift)
        candidate = np.minimum.reduceat(np.where(eligible & (score == best[group]), index, len(index)), start)
        tied = np.minimum.reduceat(np.where(inside & (score == worst[group]), position, 99), start)
        i = candidate[use]
        j = np.minimum.reduceat(np.where(position == tied[group], index, len(index)), start)[use]
        chosen[i], chosen[j] = position[j], position[i]
        used |= use
    return chosen


if __name__ == '__main__':
    generate(map(int, sys.argv[1:]))

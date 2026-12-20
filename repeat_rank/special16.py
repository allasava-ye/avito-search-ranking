import re
import numpy as np
from rapidfuzz import fuzz, process
from market15 import source, sizes, split

tokens = re.compile(r'[а-яa-z0-9]+')
fresh = re.compile(r'\bнов(ый|ая|ые|ое|ых|ого|ой)?\b')
digits = re.compile(r'\d+')


def one(frame, n, score, mode='all'):
    s = n.cumsum() - n
    g = np.arange(len(n)).repeat(n)

    def norm(x):
        a = np.asarray(x, dtype=float)
        a = a - (np.add.reduceat(a, s) / n)[g]
        return a / np.sqrt(np.add.reduceat(a * a, s) / n).clip(1e-6)[g]

    def clean(x):
        return ' '.join(tokens.findall(x.lower().replace('ё', 'е').replace('[скрыто]', ' ')))

    age = frame.item_age_days.to_numpy()
    p = frame.pctr.to_numpy()
    price = np.log1p(frame.price.to_numpy())
    low = p < (np.add.reduceat(p, s) / n)[g]
    new = age == np.minimum.reduceat(age, s)[g]
    same = np.zeros(len(age), bool)
    for k in np.unique(n):
        pos = s[n == k]
        for j in range(0, len(pos), 128):
            ix = pos[j:j + 128, None] + np.arange(k)
            gap = np.abs(age[ix][:, :, None] - age[ix][:, None, :])
            same[ix] = ((gap < 4.5) & (abs(gap - gap.round()) < 1 / 1440)).sum(2) > 1
    z = norm(score) + .45 * (new & low) - .5 * same
    if mode == 'time':
        return z

    title = [clean(t) for t in frame.title.fillna('')]
    query = [clean(q) for q in frame['query'].iloc[s].fillna('')]
    seen = np.maximum.reduceat(frame.user_item_views_7d.fillna(0).to_numpy(), s) > 0
    known = np.maximum.reduceat(frame.user_logcat_views_7d.fillna(0).to_numpy(), s) > 0
    history = np.zeros(len(z))
    related = np.zeros(len(z))
    rival = np.zeros(len(z))
    for j, (i, k, q) in enumerate(zip(s, n, query)):
        b = slice(i, i + k)
        text = title[b]
        if seen[j]:
            terms = set(q.split())
            history[b] = [len(terms.intersection(t.split())) for t in text]
        elif known[j]:
            history[b] = ['оригинал' in t for t in text]
        else:
            history[b] = [-int(bool(fresh.search(t))) for t in text]
        if digits.search(q):
            related[b] = [-int(t == q) for t in text]
        elif k > 1:
            sim = process.cdist(text, text, scorer=fuzz.ratio, workers=1)
            w = np.exp(.12 * sim)
            np.fill_diagonal(w, 0)
            near = abs(price[b, None] - price[b]) < .035
            related[b] = -(near * w).sum(1) / w.sum(1)
        if q in text:
            keys = np.array([t.partition(' ')[0][:4] + ':' + ' '.join(digits.findall(t)) for t in text])
            better = (p[b] > p[b, None]) & (price[b] <= price[b, None])
            rival[b] = -((keys == keys[:, None]) & better).sum(1)

    top = np.lexsort((-z, g))[s[:, None] + np.minimum(np.arange(5), n[:, None] - 1)]
    base = norm(z)[top]
    used = np.zeros(len(n), bool)
    result = z.copy()
    for name, signal in [('history', history), ('related', related), ('rival', rival)]:
        if mode not in ['all', name]:
            continue
        v = base + .22 * norm(signal).clip(-3, 3)[top]
        winner = v.argmax(1)
        rows = np.flatnonzero(~used & (v.max(1) > v[:, 0] + .125))
        a, b = top[rows, 0], top[rows, winner[rows]]
        result[a], result[b] = z[b], z[a]
        used[rows] = True
    return result


def apply(d, n, score, mode='all'):
    cols = 'search_id item_age_days pctr price title query user_item_views_7d user_logcat_views_7d'.split()
    chunks = []
    a = b = 0
    for day in split(d)[1]:
        f = source(day, cols + (['target'] if day < 5 else []))
        m = sizes(f.search_id)
        assert np.array_equal(n[a:a + len(m)], m)
        chunks.append(one(f, m, score[b:b + len(f)], mode))
        a += len(m)
        b += len(f)
    assert a == len(n) and b == len(score)
    return np.concatenate(chunks)

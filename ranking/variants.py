import re
from collections import Counter
from functools import lru_cache
from time import monotonic

import numpy as np
import pandas as pd
import pyarrow as pa

from lexical import fold, stop
from metric import sizes
from prepare import cache
from ranking import days
from words import part


folder = cache / 'ranking/variants'
fields = 'search_id query title price item_age_days pctr'.split()
names = ('part subordinate plus pack notation modifier bracket number_step alternatives '
         'template variants peers margin discount recency dominated unit_cost role_cost').split()
accessories = ('стекл чех накладк пленк защит детал коробк упаков футляр сумк крепл крышк держател '
               'аксессуар адаптер блок заряд бампер подставк кабел запчаст корпу переходник шлейф '
               'усилител подложк прокладк подушк разбор ремкомплект донор').split()
connectors = {'для', 'под', 'от', 'аналог', 'вместо', 'на'}
packs = ('комплект набор пакет оптом лот много пара связка сборка партия ассортимент').split()
modifiers = set('mini lite pro max ultra plus se ti super slim air xl fe neo compact sport turbo '
                'плюс про макс мини ультра лайт'.split())
quantity = re.compile(r'\b(\d{1,3})\s*(?:шт|штук|предмет|пар\b|ед\b)')
latin = re.compile(r'\b[a-z]+\b')
marks = re.compile(r'[,/()]')


@lru_cache(maxsize=65536)
def accessory(word):
    return next((stem for stem in accessories if word.startswith(stem)), '')


@lru_cache(maxsize=16384)
def parse(value):
    text = value.lower().replace('ё', 'е').replace('[скрыто]', ' ')
    words = part.findall(text)
    roots = tuple(fold(w) for w in words if w not in stop)
    nums = tuple(int(w) for w in words if w.isdecimal() and len(w) < 9)
    mods = frozenset(fold(w) for w in words if w in modifiers)
    parts = frozenset(filter(None, map(accessory, words)))
    cut = next((i for i, w in enumerate(words) if w in connectors), len(words))
    dependent = {fold(w) for w in words[cut + 1:] if w not in stop}
    if dependent:
        dependent.difference_update(fold(w) for w in words[:cut] if w not in stop)
    pack = any(w in packs for w in words)
    amount = quantity.search(text)
    count = max(1, int(amount[1])) if amount else 1
    style = int(bool(latin.search(text))) + len(marks.findall(text))
    pattern = tuple('#' if w.isdecimal() else w for w in roots)
    return roots, nums, mods, parts, dependent, pack, count, '+' in text, style, pattern


def group(query, titles, price, age, prob):
    n = len(titles)
    q, digits, levels, parts, deps, pack, count, plus, style, _ = parse(query)
    q = set(q)
    requested = set(digits)
    out = np.zeros((n, len(names)), dtype='f')
    shapes = []
    configurations = []
    exact = np.empty(n, dtype=bool)
    kinds = {}
    labels = np.empty(n, dtype='i')
    for i, title in enumerate(titles):
        roots, nums, mods, pieces, linked, kit, amount, added, marks_count, shape = parse(title)
        shapes.append(shape)
        configurations.append((shape, nums))
        exact[i] = requested.issubset(nums)
        role = bool(pieces - parts)
        linked_match = len((linked - deps) & q) / max(1, len(q))
        bundle = int(kit or amount > 1) - int(pack or count > 1)
        out[i, :6] = (role, linked_match, added - plus, bundle, marks_count - style,
                      len(mods) - len(levels))
        if digits and nums:
            extra = set(nums) - requested
            missing = requested.difference(nums)
            if extra and missing:
                nearest = min(((b - a) / max(1, a) for a in missing for b in extra), key=abs)
                out[i, 7] = np.sign(nearest) * np.log1p(abs(nearest))
            if extra and not missing:
                out[i, 6] = int(max(extra) > max(digits)) - int(min(extra) < min(digits))
        key = (roots[:1], tuple(sorted(nums)), mods, role, bundle)
        labels[i] = kinds.setdefault(key, len(kinds))
        out[i, 16] = np.log(amount)
    freq = Counter(shapes)
    out[:, 9] = [freq[shape] - 1 for shape in shapes]
    identical = Counter(configurations)
    out[:, 10] = [freq[shape] - identical[shape, nums] for shape, nums in configurations]
    peers = labels[:, None] == labels
    np.fill_diagonal(peers, False)
    weight = peers.sum(1)
    out[:, 11] = weight
    out[:, 12] = np.where(weight, prob - np.where(peers, prob, -1).max(1), 0)
    out[:, 13] = (weight * price - peers @ price) / (1 + weight)
    out[:, 14] = (weight * age - peers @ age) / (1 + weight)
    out[:, 15] = (peers & (price <= price[:, None]) & (prob > prob[:, None])).sum(1)
    same = (out[:, 0] == 0) & (out[:, 1] == 0) & (out[:, 3] == 0) & (out[:, 7] == 0)
    if digits:
        out[:, 8] = np.where(exact, 0, (exact & (prob >= prob[:, None])).sum(1))
        if (same & exact).any():
            same &= exact
    mid = np.median(price[same]) if same.any() else np.median(price)
    out[:, 17] = price - mid
    out[:, 16] = np.where(out[:, 16] > 0, out[:, 17] - out[:, 16], 0)
    return out


def build(frame):
    lengths = sizes(frame.search_id)
    starts = lengths.cumsum() - lengths
    titles = frame.title.fillna('').tolist()
    queries = frame['query'].iloc[starts].fillna('').tolist()
    price = np.log1p(frame.price.to_numpy())
    age = np.log1p(frame.item_age_days.to_numpy())
    prob = frame.pctr.to_numpy()
    out = np.empty((len(frame), len(names)), dtype='f')
    for start, n, query in zip(starts, lengths, queries, strict=True):
        batch = slice(start, start + n)
        out[batch] = group(query, titles[batch], price[batch], age[batch], prob[batch])
    assert lengths.sum() == len(frame) and np.isfinite(out).all()
    return pd.DataFrame(out, columns=['var_' + k for k in names], index=frame.index)


if __name__ == '__main__':
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    folder.mkdir(exist_ok=True, parents=True)
    for day in days:
        start = monotonic()
        frame = pd.read_parquet(cache / f'day_{day}.parquet', columns=fields)
        result = build(frame)
        assert frame.index.equals(result.index)
        dest = folder / f'{day}.parquet'
        tmp = dest.with_suffix('.tmp')
        result.to_parquet(tmp, index=False, compression='zstd')
        tmp.replace(dest)
        print(day, result.shape, round(monotonic() - start, 2), flush=True)
        del frame, result

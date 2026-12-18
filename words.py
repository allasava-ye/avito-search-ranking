import gc
import re
from collections import namedtuple
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow as pa
from rapidfuzz import fuzz, process
from rapidfuzz.distance import LCSseq

from prepare import cache


names = (
    'qlen tlen qwords twords masked qlatin latin caps punct new orig '
    'matches cover precision jac order exact contains prefix first compact '
    'tri tri_cover fuzzy fuzzy_min look translit root split '
    'qnum tnum num_cover num_conflict qcode code_cover qunit unit_cover year'
).split()

tokens = namedtuple('tokens', 'words text flat vocab grams look translit roots parts nums codes units years')
word = re.compile(r'[^\W_]+')
part = re.compile(r'\d+|[^\W\d_]+')
number = re.compile(r'\d+')
code = re.compile(r'[a-zа-я]\d|\d[a-zа-я]')
unit = re.compile(r'(\d+) ?(мм|см|км|м|мл|л|г|кг|гб|тб|мб|вт|mm|cm|km|m|ml|l|g|kg|gb|tb|mb|w)\b')
units = dict(zip('мм см км м мл л г кг гб тб мб вт'.split(), 'mm cm km m ml l g kg gb tb mb w'.split()))
new = re.compile(r'\bнов(ый|ая|ые|ое|ых|ого|ой)?\b')
latin = re.compile('[a-z]')
caps = re.compile('[A-ZА-ЯЁ]')
punct = re.compile(r'[^\w\s]')
similar = str.maketrans('авекмнорстух', 'abekmhopctyx')
phonetic = str.maketrans(dict(zip(
    'абвгдежзийклмнопрстуфхцчшщыэюя', 'a b v g d e zh z i y k l m n o p r s t u f h ts ch sh sch y e yu ya'.split()
)) | {'ь': '', 'ъ': ''})


@lru_cache(maxsize=65536)
def forms(w):
    return w.translate(similar), w.translate(phonetic)


@lru_cache(maxsize=8192)
def parse(value):
    words = word.findall(value.lower().replace('ё', 'е').replace('[скрыто]', ' '))
    text = ' '.join(words)
    vocab = set(words)
    padded = ' ' + text + ' '
    grams = set(zip(padded, padded[1:], padded[2:]))
    nums = set(number.findall(text))
    measures = {(n, units.get(u, u)) for n, u in unit.findall(text)}
    return tokens(
        words, text, ''.join(words), vocab, grams, {forms(w)[0] for w in vocab},
        {forms(w)[1] for w in vocab}, {w[:4] for w in vocab}, set(part.findall(text)),
        nums, {forms(w)[1] for w in vocab if code.search(w)}, measures,
        {n for n in nums if len(n) == 4 and '1900' <= n <= '2030'}
    )


def cover(a, b):
    return len(a & b) / len(a) if a else 0.


def compare(query, title):
    q, t = parse(query), parse(title)
    common = len(q.vocab & t.vocab)
    grams = len(q.grams & t.grams)
    fuzzy = [1. if w in t.vocab else process.extractOne(w, t.words, scorer=fuzz.ratio)[1] / 100
             for w in q.words] if t.words else []
    return (
        len(q.text), len(t.text), len(q.words), len(t.words), '[скрыто]' in query or '[скрыто]' in title,
        len(latin.findall(q.text)), len(latin.findall(t.text)), len(caps.findall(title)),
        len(punct.findall(title)), bool(new.search(t.text)), 'оригинал' in t.text,
        common, common / max(1, len(q.vocab)), common / max(1, len(t.vocab)),
        common / max(1, len(q.vocab | t.vocab)), LCSseq.similarity(q.words, t.words) / max(1, len(q.words)),
        bool(q.text) and q.text == t.text, bool(q.text) and f' {q.text} ' in f' {t.text} ',
        bool(q.text) and (t.text + ' ').startswith(q.text + ' '), bool(q.words) and q.words[0] in t.vocab,
        bool(q.flat) and q.flat in t.flat, 2 * grams / max(1, len(q.grams) + len(t.grams)),
        grams / max(1, len(q.grams)), sum(fuzzy) / max(1, len(fuzzy)), min(fuzzy, default=0.),
        cover(q.look, t.look), cover(q.translit, t.translit), cover(q.roots, t.roots), cover(q.parts, t.parts),
        len(q.nums), len(t.nums), cover(q.nums, t.nums),
        bool(q.nums and t.nums) and q.nums.isdisjoint(t.nums),
        len(q.codes), cover(q.codes, t.codes), len(q.units), cover(q.units, t.units),
        cover(q.years, t.years)
    )


def build(frame):
    x = np.empty((len(frame), len(names)), dtype=np.float32)
    pairs = zip(frame['query'].fillna('').tolist(), frame['title'].fillna('').tolist())
    for i, (query, title) in enumerate(pairs):
        x[i] = compare(query, title)
    return pd.DataFrame(x, columns=['txt_' + name for name in names])


if __name__ == '__main__':
    pa.set_cpu_count(2)
    gc.set_threshold(60000)
    for day in [*range(5), *range(8, 13)]:
        df = pd.read_parquet(cache / f'day_{day}.parquet', columns=['query', 'title'])
        features = build(df)
        path = cache / f'words_{day}.parquet'
        tmp = path.with_suffix('.tmp')
        features.to_parquet(tmp, compression='zstd', index=False)
        tmp.replace(path)
        print(day, features.shape, flush=True)

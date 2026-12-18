import re
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow as pa
from rapidfuzz import fuzz, process

from metric import sizes
from prepare import cache
from words import part, phonetic, units


folder = cache / 'v2' / 'text'
stop = set('в во на с и к со от из по для до за под купить продажа продам цена авито'.split())
ending = re.compile(r'^([а-я]{4,}?)(?:иями|ого|ему|ыми|ами|ями|ому|ую|ая|ой|ый|ые|ие|ий|ое|ых|ов|ей|ом|ам|ах|яя|а|и|ы|у|е|о|я|ю|ь)$')
used = re.compile(r'\bб[ ./\\-]?у\b')
kind = re.compile(r'\b(?:чехол|стекло|запчаст|зап част|разбор|ремонт|аренд|прокат|аксессуар|коробк|скупк|выкуп|покупк|чехлы|для |услуг|установк|доставк|под заказ|опт)')
defect = re.compile(r'\b(?:дефект|не ?рабоч|не включ|неисправ|разбит|сломан|запчаст|битый|тресну|не работает|ремонт|пятн|порван|рван)')
condition = re.compile(r'\b(?:нов(?:ый|ая|ое|ые|ом)\b|идеал|отличн|новы[ех]|не нош|не использ)')
auth = re.compile(r'\b(?:ориг|original|orig|натур|фирмен|подлин)')
copy = re.compile(r'\b(?:копия|реплик|паль\b|аналог|люкс|не ориг|подделк)')
audience = re.compile(r'\b(жен|муж|мальч|девоч|детск|дамск)')
names = (
    'stem first last start span exact_run phrase partial bag soft soft_min rare '
    'rarest precision gap rank relative num_diff num_extra num_dist model '
    'accessory defect condition used authenticity audience caps symbols'
).split()


@lru_cache(maxsize=131072)
def fold(token):
    token = units.get(token, token)
    stem = ending.sub(r'\1', token)
    return stem.translate(phonetic)


@lru_cache(maxsize=65536)
def parse(value):
    text = value.lower().replace('ё', 'е').replace('[скрыто]', ' ')
    parts = part.findall(text)
    tokens = tuple(fold(x) for x in parts if x not in stop)
    nums = {p for p in parts if p.isdecimal()}
    codes = {(a, b) for a, b in zip(tokens, tokens[1:]) if a.isdecimal() != b.isdecimal()}
    flags = (int(bool(kind.search(text))), int(bool(defect.search(text))),
             int(bool(condition.search(text))), int(bool(used.search(text))),
             int(bool(auth.search(text))) - int(bool(copy.search(text))))
    users = set(audience.findall(text))
    caps = sum(w.isupper() for w in value.split())
    symbols = sum(c in '!+/%*' for c in value)
    return tokens, ' '.join(tokens), nums, codes, flags, users, caps, symbols


def group(query, titles):
    n = len(titles)
    q, sentence, numbers, codes, flags, users, _, _ = parse(query)
    docs = [parse(t) for t in titles]
    words = list(dict.fromkeys(w for doc in docs for w in doc[0])) or ['']
    pos = {w: i for i, w in enumerate(words)}
    query = q or ('',)
    vocab = set(q)
    m = len(query)
    cross = process.cdist(query, words, scorer=fuzz.ratio, workers=1) / 100
    for i, token in enumerate(query):
        if token.isdecimal():
            cross[i] = cross[i] == 1
    soft = np.zeros((n, m))
    out = np.zeros((n, len(names)), dtype=np.float32)
    for i, (tokens, title, nums, keys, attrs, audience_tags, caps, symbols) in enumerate(docs):
        positions = [j for j, t in enumerate(tokens) if t in vocab]
        hit = len(set(tokens) & vocab)
        span = positions[-1] - positions[0] + 1 if positions else 0
        if tokens:
            matrix = cross[:, [pos[t] for t in tokens]]
            soft[i] = matrix.max(axis=1)
            out[i, 13] = matrix.max(axis=0).mean()
        out[i, :9] = (
            hit / max(1, len(vocab)), query[0] in tokens, query[-1] in tokens,
            1 / (1 + positions[0]) if positions else 0, hit / max(1, span),
            bool(q) and f' {sentence} ' in f' {title} ', fuzz.ratio(sentence, title),
            fuzz.partial_ratio(sentence, title), fuzz.token_sort_ratio(sentence, title)
        )
        distance = min((abs(int(a) - int(b)) / max(1, int(a)) for a in numbers - nums
                        for b in nums if max(len(a), len(b)) < 9), default=-1)
        out[i, 17:] = (
            len(numbers - nums), len(nums - numbers), distance, len(codes & keys) / max(1, len(codes)),
            *(a - b for a, b in zip(attrs, flags)),
            int(bool(users & audience_tags)) - int(bool(users and audience_tags and not users & audience_tags)),
            caps, symbols
        )
    freq = (soft >= .85).sum(axis=0)
    weights = np.log((n + 1) / (freq + 1)) + .5
    weights *= np.array([min(5, len(t)) if not t.isdecimal() else 4 for t in query])
    scores = soft @ weights / max(weights.sum(), 1)
    out[:, 9] = soft.mean(axis=1)
    out[:, 10] = soft.min(axis=1)
    out[:, 11] = scores
    out[:, 12] = soft[:, weights.argmax()]
    out[:, 14] = scores.max() - scores
    out[:, 15] = np.searchsorted(np.sort(scores), scores) / n
    out[:, 16] = scores - scores.mean()
    return out


def build(day):
    data = pd.read_parquet(cache / f'day_{day}.parquet', columns=['search_id', 'query', 'title'])
    values = np.empty((len(data), len(names)), dtype=np.float32)
    start = 0
    titles = data.title.fillna('').tolist()
    queries = data['query'].fillna('').tolist()
    for length in sizes(data.search_id):
        end = start + length
        values[start:end] = group(queries[start], titles[start:end])
        start = end
    assert start == len(data) and np.isfinite(values).all()
    result = pd.DataFrame(values, columns=['w_' + name for name in names])
    path = folder / f'{day}.parquet'
    tmp = path.with_suffix('.tmp')
    result.to_parquet(tmp, index=False, compression='zstd')
    tmp.replace(path)
    print(day, result.shape, flush=True)


if __name__ == '__main__':
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    folder.mkdir(exist_ok=True, parents=True)
    for day in [0, 2, 1, 3, 4, *range(8, 13)]:
        build(day)

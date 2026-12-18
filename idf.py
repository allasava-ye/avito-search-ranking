from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

from prepare import cache


folds = [[0, 2, 4], [0, 1, 3], [0, 1, 2, 4], list(range(5)), [*range(5), *range(8, 13)]]


def tokenize(day):
    table = pq.ParquetFile(cache / f'day_{day}.parquet').read(
        columns=['title', 'query'], use_threads=False)
    text = pa.concat_arrays([c.combine_chunks() for c in table.columns])
    text = pc.replace_substring(pc.utf8_lower(text.fill_null('')), '[скрыто]', ' ')
    words = pc.split_pattern_regex(pc.replace_substring(text, 'ё', 'е'), r'[^\p{L}\p{N}]+')
    flat = words.values.dictionary_encode()
    vocab = flat.dictionary.to_pylist()
    counts = csr_matrix((np.ones(len(flat), np.float32), flat.indices.to_numpy().copy(),
                         words.offsets.to_numpy().copy()), shape=(len(text), len(vocab)))
    counts.sum_duplicates()
    if '' in vocab:
        counts.data[counts.indices == vocab.index('')] = 0
        counts.eliminate_zeros()
    n = len(table)
    return vocab, counts[:n], counts[n:]


def totals(matrix, weights):
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    return np.bincount(rows, weights=weights, minlength=matrix.shape[0])


def features(day, stats, n, length):
    vocab, title, query = day
    df = np.array([stats[w] for w in vocab], dtype=np.float64)
    idf = np.log((n + 1) / (df + 1)) + 1
    matched = title.multiply(query)
    both = idf[matched.indices]
    dot = totals(matched, both ** 2 * matched.data)
    qnorm = totals(query, (idf[query.indices] * query.data) ** 2)
    tnorm = totals(title, (idf[title.indices] * title.data) ** 2)
    overlap = totals(matched, both)
    tlen = totals(title, title.data)
    qsum = totals(query, idf[query.indices])
    tsum = totals(title, idf[title.indices])

    terms = title.multiply(query.sign())
    k = 1.2 * (0.25 + 0.75 * tlen / (length / n))
    tf = terms.data * 2.2 / (terms.data + np.repeat(k, np.diff(terms.indptr)))
    bm = np.log((n + 1) / (df[terms.indices] + 0.5))
    data = {
        'idf_cos': dot / np.maximum(1, np.sqrt(qnorm * tnorm)),
        'idf_cover': overlap / np.maximum(1, qsum),
        'idf_precision': overlap / np.maximum(1, tsum),
        'idf_bm25': totals(terms, bm * tf),
        'idf_rare': tsum / np.maximum(1, np.diff(title.indptr)),
    }
    return pa.table({name: col.astype('f4') for name, col in data.items()})


def main():
    pa.set_cpu_count(1)
    pa.set_memory_pool(pa.system_memory_pool())
    stats = Counter()
    n = length = 0
    days = {}
    for end, targets in enumerate(folds):
        days[end] = tokenize(end)
        vocab, title, _ = days[end]
        freq = np.bincount(title.indices, minlength=len(vocab))
        stats.update({w: int(c) for w, c in zip(vocab, freq) if c})
        n += title.shape[0]
        length += title.data.sum(dtype=np.float64)
        for day in targets:
            path = cache / f'idf_{end}_{day}.parquet'
            data = days[day] if day <= end else tokenize(day)
            values = features(data, stats, n, length)
            pq.write_table(values, path, compression='zstd')
            del data
            print(end, day, len(values), flush=True)


if __name__ == '__main__':
    main()

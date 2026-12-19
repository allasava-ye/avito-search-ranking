import gc
import sys

from base6 import Batch, active, cache, dayparts, expected, history, np, pd, root, standard
from scipy.sparse import csr_matrix
from wordvote import parts

corpus = root / 'vocabulary'
corpus.mkdir(exist_ok=True)


def bag(raw):
    row, values = pd.factorize(raw.fillna(''))
    vocab = {}
    indices = []
    offset = [0]
    for v in values:
        words = sorted(set(parts(v)))
        indices.extend(vocab.setdefault(w, len(vocab)) for w in words)
        offset.append(len(indices))
    idx = np.array(indices, dtype='i4')
    u = np.asarray(offset, dtype='i4')
    data = csr_matrix((np.ones(len(idx), dtype='f'), idx, u), shape=(len(values), len(vocab)))[row]
    hashed = pd.util.hash_array(np.asarray(list(vocab), dtype=object))
    assert len(np.unique(hashed)) == len(vocab)
    return data, hashed


def source(d):
    fn = corpus / f'bag_{d}.npz'
    if fn.is_file():
        return
    a = pd.read_parquet(cache / f'day_{d}.parquet', columns=['query', 'title'])
    q, qs = bag(a['query'])
    t, ts = bag(a.title)
    np.savez(fn, qi=q.indices, qp=q.indptr, qs=qs, ti=t.indices, tp=t.indptr, ts=ts)
    print('words', d, len(qs), len(ts), q.nnz, t.nnz, flush=True)


def matrix(d, idx=None):
    info = np.load(corpus / f'bag_{d}.npz')

    def form(k):
        indices = info[k + 'i']
        ip = info[k + 'p']
        vocab = info[k + 's']
        m = csr_matrix((np.ones(len(indices), dtype='f'), indices, ip), shape=(len(ip) - 1, len(vocab)))
        return (m if idx is None else m[idx]), vocab

    q, s = form('q')
    t, r = form('t')
    return q, t, s, r


def entry(d):
    idx = active(d).index.to_numpy()
    q, t, s, r = matrix(d, idx)
    a = np.diff(q.indptr)
    b = np.diff(t.indptr)
    rows = np.repeat(np.arange(len(a), dtype='i4'), a * b)
    var = np.arange(len(rows), dtype='i4') - (np.cumsum(a * b, dtype='i4') - a * b)[rows]
    iq = q.indices[q.indptr[rows] + var // b[rows]]
    it = t.indices[t.indptr[rows] + var % b[rows]]
    return s[iq], r[it], rows, len(a)


def contributions(d, qa, ta):
    q, t, s, r = matrix(d)
    left = pd.Index(s).get_indexer(qa).astype('i4')
    right = pd.Index(r).get_indexer(ta).astype('i4')
    ok = (left >= 0) & (right >= 0)
    pair = left[ok].astype('i8') * len(r) + right[ok]
    unique, j = np.unique(pair, return_inverse=True)
    u, v = (unique // len(r)).astype('i4'), (unique % len(r)).astype('i4')
    qt = q.T.tocsr()
    out = np.zeros((len(qa), 2), dtype='f')
    idx = active(d).index.to_numpy()
    err, _, _ = expected(Batch(d))
    weight = np.zeros(t.shape[0], dtype='f')
    for k, target in enumerate((err, 1.0)):
        weight[idx] = target
        a = qt @ t.multiply(weight[:, None]).tocsr()
        a.sort_indices()
        out[ok, k] = np.asarray(a[u, v]).ravel()[j]
    return out


def combine(d):
    q, k, rows, size = entry(d)
    selected = q != k
    q, k, rows = q[selected], k[selected], rows[selected]
    table = np.zeros((len(q), 2), dtype='f')
    for day in history(d):
        table += contributions(day, q, k)
    gain = table[:, 0] / (table[:, 1] + 70.0)
    amount = np.bincount(rows, minlength=size).clip(1)
    mean = np.bincount(rows, gain, minlength=size) / amount
    high = np.zeros(size, dtype='f')
    low = high.copy()
    np.maximum.at(high, rows, gain)
    np.minimum.at(low, rows, gain)
    return mean.astype('f'), high + low


def signals(d):
    batch = Batch(d)
    raw = zip(*(combine(k) for k in dayparts(d)))
    preds = [standard(np.concatenate(part), batch.n).clip(-2.5, 2.5) for part in raw]
    values = np.mean(preds, axis=0).astype('f')
    out = (batch.z + 0.25 * values).astype('f')
    assert np.isfinite(out).all()
    np.savez(root / f'language_{d}.npz', other_gain=out)


if __name__ == '__main__':
    for day in map(int, sys.argv[1:]):
        for k in dayparts(day):
            source(k)
            gc.collect()
        if day >= 2:
            signals(day)
            gc.collect()

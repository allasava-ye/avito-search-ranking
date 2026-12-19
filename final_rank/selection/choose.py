from functools import lru_cache

from base6 import Batch, cache, file, np, root, standard

from metric import discount


def solve(head, extra, cap=3):

    @lru_cache(None)
    def step(i, k, t):
        if t == 0:
            return np.zeros(len(head)), np.zeros(len(head), dtype='i8')
        opts = []
        if i > t - k:
            opts.append(step(i - 1, k, t))
        if k:
            val, path = step(i, k - 1, t - 1)
            opts.append((val + extra[:, k - 1] * discount[t - 1], path * 16 + 9 + k))
        if t > k:
            val, path = step(i - 1, k, t - 1)
            opts.append((val + head[:, i - 1] * discount[t - 1], path * 16 + i - 1))
        value, code = opts[0]
        for w, c in opts[1:]:
            good = w > value
            value, code = np.where(good, w, value), np.where(good, c, code)
        return value, code

    values, paths = zip(*(step(10, k, 10) for k in range(cap + 1)))
    step.cache_clear()
    bits = np.array(paths).T[:, :, None] >> (4 * np.arange(9, -1, -1))
    return np.array(values).T, (bits & 15).astype('i4')


def optimal(batch, utility, threshold, cap=3):
    n, g = batch.n, batch.g
    inc = batch.old
    outside = np.where(batch.p > threshold, utility, -np.inf)
    take = np.lexsort((-outside, g))
    extra = take[batch.s[:, None] + np.minimum(np.arange(cap), n[:, None] - 1)]
    avail = np.maximum(0, np.minimum(n - threshold, cap))
    pool = np.concatenate((inc, extra), axis=1)
    values, index = solve(utility[inc], utility[extra], cap)
    ids = pool[np.arange(len(n))[:, None, None], index]
    k = np.arange(cap + 1)
    feasible = k <= avail[:, None]
    short = n <= 10
    ids[short] = batch.old[short, None, :]
    value = np.where(feasible, values, -np.inf)
    value[short, 0] = (utility[batch.old[short]] * batch.valid[short]) @ discount
    return value, ids


def swap(head, extra, cap=3):
    empty = np.zeros(len(head)), np.zeros(len(head), dtype='i8')
    fail = np.full(len(head), -np.inf), empty[1]
    dim = head.shape[1]

    @lru_cache(None)
    def take(mask, k, new):
        if not k:
            return empty
        if mask.bit_count() < k:
            return fail
        i = (mask & -mask).bit_length() - 1
        tail = mask ^ (1 << i)
        best, path = take(tail, k, new)
        val, code = take(tail, k - 1, new + 1)
        change = val + discount[i] * (extra[:, new] - head[:, i])
        bits = (i ^ (dim + new)) << (4 * i)
        ok = change > best
        return np.where(ok, change, best), np.where(ok, code ^ bits, path)

    score, code = zip(*(take((1 << dim) - 1, k, 0) for k in range(cap + 1)))
    take.cache_clear()
    index = np.arange(dim)
    changes = (np.array(code).T[:, :, None] >> (4 * index)) & 15
    return np.array(score).T, index ^ changes


def options(l, utility, threshold=10):
    rows = np.lexsort((-np.where(l.p > threshold, utility, -np.inf), l.g))
    extra = rows[l.s[:, None] + np.minimum(l.n[:, None] - 1, np.arange(3))]
    values = np.where(l.p[extra] > threshold, utility[extra], -np.inf)
    head = utility[l.old]
    delta, index = swap(head, values)
    pool = np.column_stack((l.old, extra))
    lists = pool[np.arange(len(pool))[:, None, None], index]
    short = l.n < 10
    lists[short] = l.old[short, None, :]
    delta[short, 1:] = -np.inf
    delta = delta / (head @ discount)[:, None]
    return delta, lists


def fill(l, ids, scores, cut=20):
    extra = np.lexsort((-np.where(l.p > cut, scores, -np.inf), l.g))
    entrant = l.p[ids] > 10
    k = entrant.cumsum(1)
    choose = extra[l.s[:, None] + np.minimum(l.n[:, None] - 1, (k - 1).clip(min=0))]
    assert np.all(l.p[choose[entrant]] > cut)
    return np.where(entrant, choose, ids)


def bundle(delta, ids, fee=0.0):
    allowed = np.array([0, 2, 3])
    best = (delta[:, allowed] - fee * allowed).argmax(1)
    return ids[np.arange(len(ids)), allowed[best]]


def forecast(d):
    batch = Batch(d)
    old, z = batch.old, batch.z
    previous = np.load(cache / f'step4/candidate_{d}.npy')
    protected = np.maximum.reduceat(previous != batch.b, batch.s)
    semantic = standard(np.load(file(d, 'semantic')).mean(0).mean(1), batch.n)

    def signal(name, key):
        with np.load(root / f'{name}_{d}.npz') as raw:
            return raw[key].astype('f8')

    def utility(values):
        return np.exp(0.5 * values.clip(-6, 6))

    words = signal('copy', 'combo_plain')
    trace = signal('tracer', 'broad')
    extra = signal('language', 'other_gain')
    gains, lists = options(batch, utility(z + 0.2 * (semantic - z)))
    near = bundle(gains, lists, 0.0004)
    values, choices = optimal(batch, utility(z + 0.7 * (words - z)), 10)
    lift = values[:, 3] / values[:, 0] - 1.0
    use = (lift > 0) & ~protected & ((near == old).all(1) | (lift > gains[:, 1:].max(1)))
    near = np.where(use[:, None], choices[:, 3], near)

    scores, ids = optimal(batch, utility(trace), 20)
    proposal = bundle(scores - scores[:, :1], ids)
    proposal[protected] = old[protected]
    deep = fill(batch, proposal, 0.3 * z + 0.4 * semantic + 0.3 * words)
    rows = np.where((near == old).all(1)[:, None], deep, near)

    p = batch.p[rows]
    region = (p <= 10) & (p > 1) & batch.valid
    seen = np.where(region, (z + (extra - z) * 0.2)[rows], -np.inf)
    best = np.take_along_axis(rows, np.argsort(-seen, axis=1, kind='stable'), axis=1)
    r = (region.cumsum(1) - 1).clip(0)
    final = np.where(region, np.take_along_axis(best, r, axis=1), rows)
    assert np.all(batch.g[final] == np.arange(len(batch.n))[:, None])
    assert np.unique(final[batch.valid]).size == batch.valid.sum()
    return final


if __name__ == '__main__':
    for day in (2, 3, 4, 8):
        np.save(file(day, 'final'), forecast(day))

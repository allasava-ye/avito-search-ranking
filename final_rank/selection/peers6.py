import gc
import sys
from time import monotonic

from base6 import active, np, pd, root, sizes, standard


def norm(x):
    return x / np.sqrt((x * x).sum(-1, keepdims=True)).clip(0.0001)


def projection():
    file = root / 'basis.npz'
    if not file.exists():
        t = np.load(root / 'text_0.npz')['t'].astype('f')
        center = t.mean(0)
        t -= center
        d, v = np.linalg.eigh((t.T @ t) / len(t))
        axes = v[:, ::-1]
        scales = d[::-1].clip(1.0e-7) ** -0.25
        np.savez(file, mean=center, axes=axes, scales=scales)
    info = np.load(file)
    return info['mean'], info['axes'], info['scales']


def pack(d):
    data = np.load(root / f'text_{d}.npz')
    center, ax, scale = projection()
    title = (data['t'].astype('f') - center) @ ax
    query = (data['q'].astype('f') - center) @ ax
    return title, query, data['ix'], scale


def residual(d):
    title, query, ix, scale = pack(d)
    return norm(title * scale)[:, :96], norm(query * scale)[:, :96], ix


def rel(x, key, n):
    return standard(x[key], n).clip(-4, 4).astype('f')


def neighbors(t, q, n, x, scale):
    w = t.shape[1]
    i = np.arange(w)[None, :]
    live = i < n[:, None]
    off = (i[:, None, :] != i[:, :, None]) & live[:, None, :]
    count = (n - 1).clip(1)[:, None].astype('f')
    a = norm(t)
    h = norm(t * scale)
    j = norm(q)
    bq = norm(q * scale)
    sim = a @ a.transpose(0, 2, 1)
    ws = h @ h.transpose(0, 2, 1)
    raw = ((t - q[:, None, :]) ** 2).sum(-1)
    sem = (a * j[:, None, :]).sum(-1)
    near = (h * bq[:, None, :]).sum(-1)
    av = (a * live[:, :, None]).sum(1) / n[:, None]
    center = norm(av.astype('f'))
    tq = (a * center[:, None, :]).sum(-1)
    focus = norm(j - center * (j * center).sum(1, keepdims=True))
    delta = (a * focus[:, None, :]).sum(-1)
    dispersion = (sim * off).sum(-1) / count
    out = dict(
        dist_q=raw,
        sim0=sem,
        sim_white=near,
        sim_common=tq,
        sim_delta=delta,
        density=dispersion,
        dense_w=(ws * off).sum(-1) / count,
        other_norm=np.sqrt((t * t).sum(-1)),
        quality=sem - dispersion,
        excess_white=near - sem,
    )

    def soft(logits):
        z = np.where(off, logits, -1.0e6)
        wt = np.exp(z - z.max(-1, keepdims=True)) * off
        return wt / wt.sum(-1, keepdims=True).clip(0.001)

    def column(k):
        return x[:, :, k]

    pr, p, cross, view = (column(k) for k in range(4))

    def diff(v):
        return v[:, :, None] - v[:, None, :]

    def collect(key, w):
        rate = w @ x
        for v, name in enumerate(('logprice', 'prob', 'cross', 'view', 'budget', 'age', 'lex', 'price')):
            out[key + name] = rate[:, :, v] if name == 'view' else (x[:, :, v] - rate[:, :, v])
        out[key + 'cheap'] = (w * (diff(pr) < -0.01)).sum(-1)
        out[key + 'better'] = (w * ((diff(p) < 0) & (diff(pr) >= 0))).sum(-1)
        out[key + 'rare'] = w.sum(1)
        out[key + 'tight'] = (w * w).sum(-1)

    base = soft(sim * 9)
    fine = soft(ws * 27)
    collect('graph_', base)
    collect('close_', fine)
    out['dense_var'] = (sim**2 * off).sum(-1) / count - dispersion**2
    out['closest'] = np.where(off, ws, -1).max(-1)
    out['mini'] = np.where(off, sim, -1).max(-1)
    out['unique'] = np.log1p(((ws > 0.80) & off).sum(-1))
    out['premium'] = (fine * np.tanh(diff(pr)) * np.tanh(diff(p))).sum(-1)
    out['diff_qual'] = (base * diff(near)).sum(-1)
    out['density_p'] = (ws * off * (p[:, None, :] > 1)).sum(-1) / count
    out['density_cross'] = (ws * off * (cross[:, None, :] > 0.5)).sum(-1) / count
    out['rel_view'] = np.where(off & (view[:, None, :] > 0), ws, -1.0).max(-1)
    out['alt_match'] = (fine * (np.abs(diff(pr)) < 0.035)).sum(-1)
    out['other_price'] = (soft(-np.abs(diff(pr)) * 7) * (ws - near[:, :, None])).sum(-1)
    out['rivals'] = (soft(ws * 14 + np.maximum(0.0, -diff(p)) * 1.5) * (diff(pr))).sum(-1)
    out['rivals_ok'] = ((diff(pr) < 0) & (diff(cross) > 0) & off).sum(-1) / count
    out['recall_qual'] = (soft(7 * ws + 1.6 * cross[:, None, :]) * diff(p)).sum(-1)
    out['recall_last'] = (soft(7 * ws - 1.6 * np.abs(diff(pr))) * diff(cross)).sum(-1)
    return {k: v[live].astype('f') for k, v in out.items()}


def build(day):
    path = root / f'peers_{day}.parquet'
    if path.exists():
        return
    start = monotonic()
    t, q, ix, scale = pack(day)
    n = sizes(active(day).search_id)
    cols = 'price prob_z cross_std seen_candidate past_relative fresh_z txt_tri_std cost_z'.split()
    f = pd.read_parquet(root / f'features_{day}.parquet', columns=cols).fillna(0.0)
    f['price'] = np.log1p(f.price)
    v = f[cols].to_numpy(dtype='f')
    assert len(v) == n.sum() and len(n) == len(q) and len(ix) == len(v)
    s = np.cumsum(n) - n
    data = []
    for i in range(0, len(n), 96):
        sl = slice(i, i + 96)
        z = n[sl]
        r = s[sl, None] + np.minimum(np.arange(z.max())[None, :], z[:, None] - 1)
        data.append(neighbors(t[ix[r]], q[sl], z, v[r], scale))
    out = pd.DataFrame({k: np.concatenate([a[k] for a in data]) for k in data[0]})
    for k in [
        'quality',
        'sim0',
        'sim_white',
        'sim_delta',
        'density',
        'dense_w',
        'graph_logprice',
        'close_logprice',
        'closest',
        'mini',
        'other_norm',
        'graph_rare',
        'diff_qual',
    ]:
        out['rel_' + k] = rel(out, k, n)
    assert np.isfinite(out.to_numpy()).all() and len(out) == len(f)
    out.to_parquet(path, compression='zstd', index=False)
    print(day, out.shape, round(monotonic() - start, 1), flush=True)


if __name__ == '__main__':
    for day in map(int, sys.argv[1:]):
        build(day)
        gc.collect()

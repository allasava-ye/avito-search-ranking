import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import logit
from sklearn.feature_extraction.text import HashingVectorizer

from metric import sizes, ideal
from market15 import source
from rank15 import ranks
from neighbours import folder

cols = 'search_id item_id day pctr price item_age_days category location_id query title user_known user_history_present user_views_7d user_item_views_7d user_logcat_views_7d user_logcat_hours_since_view user_logcat_median_view_price_7d user_item_hours_since_view'.split()
fields = 'size cat price age p views focus share item last lastcat budget distance len tokens qlen qtokens exact precision nmiss nextra ratio partial strength price_z price_pct price_std age_z age_pct age_std p_std p_pct p_z p_delta p_gap distance_delta strength_z cheap_share recent_share intent_share family_share sim_share txt_tri txt_cover txt_num_cover txt_num_conflict txt_fuzzy txt_unit_cover sem_cos cross w_rare w_num_extra w_soft_min w_used w_defect w_precision w_accessory w_condition var_part var_role_cost pstd pcenter pctr_down1 pctr_up1'.split()


def read27(d, columns=cols):
    return pd.read_parquet(f'.cache/day_{d}.parquet', columns=columns + (['target'] if d < 5 else []))


def getday(d):
    f = read27(d)
    f['query'] = f['query'].fillna('').str.lower().str.replace('ё', 'е', regex=False).str.split().str.join(' ')
    f['title'] = f.title.fillna('').str.lower().str.replace('ё', 'е', regex=False)
    n = sizes(f.search_id)
    s = n.cumsum() - n
    g = np.arange(len(n)).repeat(n)
    y = f.target.to_numpy() if d < 5 else np.zeros(len(f))
    active = np.maximum.reduceat(y, s) > 0 if d < 5 else np.ones(len(n), bool)
    return dict(f=f, n=n, g=g, s=s, y=y, active=active, day=d)


def material(d):
    data = getday(d)
    f, n, s, g = [data[k] for k in ['f', 'n', 's', 'g']]
    x = {}
    for key, col in [
        ('p', 'pctr'),
        ('age', 'item_age_days'),
        ('views', 'user_views_7d'),
        ('logcat', 'user_logcat_views_7d'),
        ('budget', 'user_logcat_median_view_price_7d'),
        ('tm', 'user_logcat_hours_since_view'),
        ('loc', 'location_id'),
        ('cat', 'category'),
        ('price', 'price'),
        ('seen', 'user_item_views_7d'),
    ]:
        x[key] = f[col].fillna(-1).to_numpy().astype('d')
    x['tm'] *= 3600
    x['price'] = np.log1p(x['price'].clip(0))
    x['id'] = pd.factorize(f.item_id)[0]
    x['qid'] = pd.factorize(f['query'])[0][s]
    x['tid'] = pd.factorize(f.title)[0]
    x['sort'] = np.lexsort((np.arange(len(g)), x['age'], x['views'], x['id']))
    top = np.minimum.reduceat(
        np.where(x['logcat'] == np.maximum.reduceat(x['logcat'], s)[g], np.arange(len(g)), len(g)), s
    )
    x['top'] = top
    x['profile'] = (
        f.iloc[top]
        .groupby(
            [
                'location_id',
                'category',
                'user_views_7d',
                'user_logcat_views_7d',
                'user_logcat_median_view_price_7d',
            ],
            sort=False,
        )
        .ngroup()
        .fillna(-1)
        .to_numpy()
    )
    x['time'] = x['tm'][top]
    use = np.flatnonzero((x['profile'] >= 0) & (x['time'] >= 0))
    x['torder'] = use[np.lexsort((x['time'][use], x['profile'][use]))]
    x['rank'] = ranks(x['p'], n)
    for k in ['p', 'price', 'age']:
        v = x[k] if k != 'age' else np.log1p(x[k])
        mu = np.add.reduceat(v, s) / n
        err = v - mu[g]
        sd = np.sqrt(np.add.reduceat(err * err, s) / n)
        x[k + 'mean'] = mu
        x[k + 'sd'] = sd
        x[k + 'z'] = err / (sd[g] + 0.001)
    hv = HashingVectorizer(
        n_features=2**20, alternate_sign=False, dtype='f', token_pattern=r'\w+', ngram_range=(1, 2)
    )
    clean = lambda t: t.str.replace(r'([а-яa-z])(\d)', r'\1 \2', regex=True).str.replace(
        r'(\d)([а-яa-z])', r'\1 \2', regex=True
    )
    x['q'] = hv.transform(clean(f['query'].iloc[s]))
    x['t'] = hv.transform(clean(f.title))
    x['qt'] = np.asarray(x['t'].multiply(x['q'][g]).sum(1)).ravel()
    x.update(n=n, s=s, g=g, active=data['active'], y=data['y'])
    return x


def rowmap(x, mask):
    g = x['g']
    ix = np.flatnonzero((mask & x['active'])[g])
    z = np.full(len(g), -1, 'i')
    z[ix] = np.arange(len(ix))
    return ix, z


def events(x, mask):
    g, n, p, age, views, ids, order = [x[k] for k in ['g', 'n', 'p', 'age', 'views', 'id', 'sort']]
    l, r = [], []
    order = order[mask[g[order]]]
    for gap in [1, 2, 3, 4, 6, 9, 13, 20]:
        a, b = order[:-gap], order[gap:]
        same = (ids[a] == ids[b]) & (views[a] == views[b])
        if gap >= 6:
            same &= age[b] - age[a] < 0.12
        l.append(a[same])
        r.append(b[same])
    i, j = np.concatenate(l), np.concatenate(r)
    keys, t, cnt = np.unique(g[i] * len(n) + g[j], return_inverse=True, return_counts=True)
    left, right = keys // len(n), keys % len(n)
    delta = p[j] - p[i]
    duration = 86400 * (age[j] - age[i])

    def med(v):
        ix = np.lexsort((v, t))
        end = cnt.cumsum()
        return 0.5 * (v[ix[end - 1 - cnt // 2]] + v[ix[end - 1 - (cnt - 1) // 2]])

    def summ(v):
        return np.bincount(t, weights=v)

    def maximum(v):
        a = np.full(len(keys), -np.inf)
        np.maximum.at(a, t, v)
        return a

    dt = med(duration)
    same = x['qid'][left] == x['qid'][right]
    loc = x['loc'][i] == x['loc'][j]
    common = (x['tm'][i] >= 0) & (x['tm'][j] >= 0)
    clock = common & (abs(x['tm'][j] - x['tm'][i] - duration) < 12)
    strength = (
        np.log1p(cnt)
        + 0.6 * same
        + 0.6 * (summ(loc) > 0)
        + 1.4 * (summ(clock) > 0)
        + 0.7 * (views[x['s'][left]] > 0)
        - 0.36 * np.log1p(dt / 90)
    )
    mid = med(delta)
    residual = delta - mid[t]
    spread = med(abs(residual))
    rate = np.log((p[j] + 0.005) / (p[i] + 0.005))
    slope = med(rate)
    norm = residual / (spread[t] + 0.002)
    dev = np.abs(residual)
    inc = delta > 0.009
    sharp = (residual > 0.008) & inc
    stable = np.abs(delta) < 0.0025
    noise = np.maximum(0.002, spread[t])
    clean = loc & ((views[i] > 0) | clock | (cnt[t] >= 2))
    consistent = clean & (duration > 1) & (duration < 7200)
    peer = (summ(stable)[t] - stable) / (cnt[t] - 1).clip(1)
    quality = consistent * (0.35 + 0.3 * clock + 0.35 * peer)
    sig = quality * np.minimum(1, np.maximum(0, (np.where(cnt[t] >= 3, residual, delta) - 0.004) / 0.020))
    mean = np.where(cnt[t] > 1, (summ(delta)[t] - delta) / (cnt[t] - 1).clip(1), 0)
    u = delta - mean
    margin = maximum(residual)
    fields = dict(
        raw=delta,
        log=rate,
        dt=np.log1p(duration),
        relative=duration - dt[t],
        count=cnt[t],
        size=cnt[t] / n[g[i]],
        reach=cnt[t] / n[g[j]],
        city=loc,
        clock=clock,
        common=common,
        same=same[t],
        strength=strength[t],
        median=mid[t],
        spread=spread[t],
        dist=residual,
        z=norm,
        rr=rate - slope[t],
        rank=x['rank'][j] - x['rank'][i],
        other=p[j],
        rise=inc,
        stable=stable,
        peer=peer,
        signal=sig,
        mean=mean,
        excess=u,
        peak=margin[t],
        gap=residual - margin[t],
        otherup=summ(sharp)[t] - sharp,
        otherdown=summ(delta < -0.01)[t] - (delta < -0.01),
        shock=dev / noise,
        portion=residual / (0.002 + summ(dev)[t]),
        latest=x['pz'][j] - x['pz'][i],
        pricediff=x['price'][j] - x['price'][i],
    )
    return i, j, t, left, right, dt, strength, sig, fields


def features(x, mask):
    ix, back = rowmap(x, mask)
    n, s, g = x['n'], x['s'], x['g']
    i, j, t, left, right, dt, strength, sig, fields = events(x, mask)
    rows = len(ix)
    m = len(g)
    out = {}

    def add(key, v):
        assert len(v) == rows
        out[key] = np.asarray(v, 'f')

    def aggregate(key, src, values, method='max'):
        take = back[src] >= 0
        pos = back[src[take]]
        if method == 'sum':
            r = np.bincount(pos, weights=values[take], minlength=rows)
        else:
            r = np.zeros(rows, 'f')
            if method == 'max':
                np.maximum.at(r, pos, values[take])
            else:
                np.minimum.at(r, pos, values[take])
        add(key, r)

    chance = np.zeros(m, 'f')
    np.maximum.at(chance, i, sig)
    for prefix, src, dst in [('f', i, j), ('b', j, i)]:
        priority = strength[t] + 0.5 * np.log1p(fields['peer']) + 0.8 * fields['clock'] - 0.25 * fields['dt']
        perm = np.lexsort((-priority, src))
        first = perm[np.r_[True, src[perm][1:] != src[perm][:-1]]]
        first = first[back[src[first]] >= 0]
        u = back[src[first]]
        v = dst[first]

        def fill(key, vals, u=u, prefix=prefix):
            r = np.zeros(rows, 'f')
            r[u] = vals
            add(prefix + '_' + key, r)

        fill('hit', 1)
        for k, values in fields.items():
            fill(k, values[first])
        for k in ['pricez', 'pz', 'agez', 'qt', 'rank']:
            fill(k, x[k][v])
        for k in ['raw', 'dist', 'z', 'signal', 'log', 'stable', 'strength']:
            aggregate(prefix + '_max' + k, src, fields[k])
            if k in ['raw', 'dist']:
                aggregate(prefix + '_min' + k, src, fields[k], 'min')
        aggregate(prefix + '_num', src, np.ones(len(src)), 'sum')
        aggregate(prefix + '_sum', src, sig, 'sum')
        aggregate(prefix + '_otherwin', src, chance[dst])
        if prefix == 'f':
            fill('query', np.asarray(x['t'][src[first]].multiply(x['q'][g[v]]).sum(1)).ravel())
    keep = mask & x['active']
    r = n[keep]
    start = r.cumsum() - r
    group = np.arange(len(r)).repeat(r)
    for key in [
        'f_signal',
        'f_hit',
        'b_hit',
        'f_maxsignal',
        'f_raw',
        'b_raw',
        'f_dist',
        'b_dist',
        'f_strength',
        'f_num',
        'b_num',
    ]:
        a = out[key]
        add(key + '_all', np.add.reduceat(a, start)[group] / r[group])
        add(key + '_lead', np.maximum.reduceat(a, start)[group] - a)
    add('change', out['f_dist'] - out['b_dist'])
    add('forward', out['f_raw'] - out['b_raw'])
    add('longer', out['f_dt'] - out['b_dt'])
    add('burst', out['f_maxsignal'] * out['b_maxsignal'])
    add('adjacent', out['f_hit'] * out['b_hit'])
    add('trend', out['f_maxraw'] - out['f_minraw'])
    add('down', out['b_maxraw'] - out['b_minraw'])
    add('stable', out['f_peer'] * out['f_stable'])
    add('organic', out['f_maxsignal'] - out['b_maxsignal'])
    for k in ['p', 'price', 'age']:
        add(k + '_rank', x[k + 'z'][ix])
    add('reforms', out['f_query'] - x['qt'][ix] * out['f_hit'])
    peak = np.maximum.reduceat(chance, s)
    idx = np.minimum.reduceat(np.where(chance >= peak[g], np.arange(m), m), s)
    for tag in ['next', 'prev']:
        forward = tag == 'next'
        src, dst = (left, right) if forward else (right, left)
        conf = strength - 0.2 * np.log1p(dt)
        order = x['torder'][mask[x['torder']]]
        a, b = order[:-1], order[1:]
        gap = x['time'][b] - x['time'][a]
        ok = (gap > 0) & (gap <= 7200) & (x['profile'][a] == x['profile'][b])
        h, k = (a[ok], b[ok]) if forward else (b[ok], a[ok])
        u = np.r_[src, h]
        v = np.r_[dst, k]
        delay = np.r_[dt, gap[ok]]
        rel = np.r_[conf, 2.7 - 0.35 * np.log1p(gap[ok] / 60)]
        for z, score in [('close', rel), ('choice', rel + 5 * peak[v])]:
            target = np.full(len(n), -1)
            o = np.lexsort((-score, u))
            target[u[o[::-1]]] = o[::-1]
            take = target[g[ix]]
            valid = (take >= 0) & (score[take] > 0.25)
            if z == 'choice':
                valid &= peak[v[take]] > 0.15
            pos = np.flatnonzero(valid)
            old = ix[pos]
            sel = take[pos]
            new = v[sel]
            chosen = idx[new]

            def emit(k, val, pos=pos, tag=tag, z=z):
                arr = np.zeros(rows, 'f')
                arr[pos] = val
                add(tag + '_' + z + '_' + k, arr)

            emit('gap', np.log1p(delay[sel]))
            emit('other', peak[new])
            emit('same', x['qid'][g[old]] == x['qid'][new])

            def sim(b, old=old):
                return np.asarray(x['t'][old].multiply(b).sum(1)).ravel()

            if z == 'close':
                a = sim(x['q'][new])
                emit('query', a)
                emit('improve', a - x['qt'][old])
                emit('overlap', np.asarray(x['q'][g[old]].multiply(x['q'][new]).sum(1)).ravel())
                for field in ['price', 'age', 'p']:
                    val = x[field][old]
                    val = np.log1p(val) if field == 'age' else val
                    d = val - x[field + 'mean'][new]
                    emit(field + '_mu', d)
                    emit(field + '_dev', abs(d) / (x[field + 'sd'][new] + 0.05))
                    emit(field + '_gain', abs(x[field + 'z'][old]) - abs(d) / (x[field + 'sd'][new] + 0.05))
            else:
                emit('title', sim(x['t'][chosen]))
                emit('item', x['id'][old] == x['id'][chosen])
                for field in ['price', 'age', 'p']:
                    a = x[field]
                    v1 = np.log1p(a[old]) - np.log1p(a[chosen]) if field == 'age' else a[old] - a[chosen]
                    emit(field + '_gap', v1)
                    emit(field + '_dev', abs(v1))
    return np.column_stack(list(out.values())).astype('f'), list(out)


def groupsoft(g, s, u, weight):
    mass = np.add.reduceat(u, s)[g]

    def objective(z, data):
        t = np.exp(z.clip(-15, 15))
        p = t / np.add.reduceat(t, s)[g]
        return (p * mass - u) * weight, (mass * p * (1 - p) * weight).clip(1e-5)

    return objective


modes = ['regular', 'regime', 'small', 'lambda', 'depth']


def static(d):
    f = source(d, ['search_id', 'pctr'] + (['target'] if d < 5 else []))
    n = sizes(f.search_id)
    s = n.cumsum() - n
    g = np.arange(len(n)).repeat(n)
    sep = fields.index('txt_tri')
    market = pd.read_parquet(f'.cache/fifteenth/market_{d}.parquet', columns=fields[:sep])
    terms = pd.read_parquet(f'.cache/step6/features_{d}.parquet', columns=fields[sep:-4] + ['pctr'])
    p = f.pctr.to_numpy()
    np.testing.assert_allclose(terms.pop('pctr'), p, atol=0.000001)
    np.testing.assert_allclose(market.p, p, atol=0.000001)
    change = logit(p.clip(0.001, 0.99))
    center = change - (np.add.reduceat(change, s) / n)[g]
    std = center / np.sqrt((np.add.reduceat(center * center, s) / n)[g] + 0.0001)
    order = np.lexsort((-p, g))
    pos = np.empty(len(p), 'i')
    pos[order] = np.arange(len(p))
    up = p[order[np.maximum(pos - 1, s[g])]] - p
    down = p - p[order[np.minimum(pos + 1, s[g] + n[g] - 1)]]
    x = np.column_stack([market.to_numpy('f'), terms.to_numpy('f'), std, center, down, up]).astype('f')
    return np.nan_to_num(x, nan=-777)


def batches():
    blocks = {}
    for d in range(4):
        x = material(d)
        raw = static(d)
        rng = np.random.default_rng(43361 + d)
        masks = [rng.random(len(x['n'])) < 0.31 for _ in range(2)]
        if d == 3:
            masks.insert(0, np.ones(len(x['n']), bool))
        for tag, mask in zip((['full', 0, 1] if d == 3 else [0, 1]), masks):
            dyn, names = features(x, mask)
            active = x['active']
            n = x['n'][mask & active]
            y = x['y'][(mask & active)[x['g']]]
            take = mask[active].repeat(x['n'][active])
            z = np.column_stack([raw[take], dyn.astype('f2')])
            assert len(y) == len(z) and np.isfinite(z).all()
            blocks[d, tag] = z, y, n
        print('features', d, flush=True)
        del x
    return blocks, names


def fit(mode, batches, names):
    blocks = []
    for d in range(4):
        for tag in ['full', 0, 1] if d >= 3 else [0, 1] if mode != 'regime' else [0]:
            if mode == 'small' and d == 3 and tag == 'full':
                continue
            x, y, n = batches[d, tag]
            blocks.append((x, y, n, np.full(len(n), d), np.full(len(n), 0.7 if tag == 'full' else 1.0)))
    x, y, n, day, w = [np.concatenate(t) for t in zip(*blocks)]
    del blocks
    g = np.arange(len(n)).repeat(n)
    s = n.cumsum() - n
    ygain = y / ideal(y, n)[g]
    if mode == 'regime':
        w *= np.where(day >= 3, 3.0, 0.45)
    elif mode == 'small':
        w *= np.where(day >= 3, 2.0, 0.65)
    else:
        w *= np.where(day >= 3, 1.65, 0.85)
    config = dict(
        verbosity=-1,
        num_leaves=21,
        learning_rate=0.058,
        max_bin=96,
        feature_fraction=0.78,
        lambda_l2=3,
        num_threads=3,
        seed=1261,
        min_data_in_leaf=96,
        deterministic=True,
        force_col_wise=True,
        objective='binary',
    )
    group = None
    label = (y > 0).astype(float)
    weight = w[g] * (1 + 0.8 * (y == 3))
    if mode in ['regular', 'regime']:
        weight = None
        config.update(objective=groupsoft(g, s, ygain, w[g]))
    if mode == 'lambda':
        group = n
        weight = w[g]
        label = y
        config.update(objective='lambdarank', label_gain=[0, 1, 2, 3], lambdarank_truncation_level=11)
    if mode == 'small':
        config.update(num_leaves=13, learning_rate=0.07, seed=180)
    if mode == 'depth':
        config.update(num_leaves=38, learning_rate=0.045, seed=180)
    print(mode, x.shape, flush=True)
    data = lgb.Dataset(x, label=label, weight=weight, group=group, feature_name=fields + names)
    model = lgb.train(config, data, num_boost_round=165)
    model.save_model(str(folder / f'{mode}.txt'))


def shifts(x, dyn, names, models):
    a = np.column_stack([x, dyn.astype('f2')])
    dynamic = np.array([k not in ['p_rank', 'age_rank', 'price_rank'] for k in names])

    def predict():
        return np.array([m.predict(a, num_threads=2, raw_score=True) for m in models], dtype='f')

    full = predict()
    a[:, len(fields) :][:, dynamic] = 0
    return (full - predict()).astype('d').mean(0)


def main():
    folder.mkdir(exist_ok=True, parents=True)
    data, names = batches()
    for mode in modes:
        fit(mode, data, names)


if __name__ == '__main__':
    main()

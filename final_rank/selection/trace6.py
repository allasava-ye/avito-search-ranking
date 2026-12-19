import gc
import sys
from functools import lru_cache
from time import monotonic

from base6 import active, cache, dayparts, np, pd, root, sizes, standard
from rapidfuzz import fuzz, process

from ranking.history import links, profile
from ranking.neighbors import tokens

rawcols = list(
    dict.fromkeys(
        list(profile)
        + 'search_id item_id query title pctr item_age_days price price_vs_user_logcat_median_7d user_item_views_7d user_item_hours_since_view user_logcat_hours_since_view'.split()
    )
)
passages = root / 'paths'
passages.mkdir(exist_ok=True)
other = {
    'x_{}': 'cost_rank cost_med cost_std fresh_rank hist_close prob_rank prob_gap prob_std prob_mean txt_num_cover txt_num_conflict txt_tri txt_qlen txt_tlen txt_count txt_precision txt_exact txt_fuzzy txt_fuzzy_min txt_translit txt_tnum txt_caps txt_punct',
    'v2/text/{}': 'w_precision w_gap w_rare w_num_extra w_soft_min w_phrase w_accessory w_condition w_used w_defect w_authenticity w_num_dist w_model',
    'v2/group/{}': 'g_round g_duplicate g_density g_age_density g_dominated g_fresher',
    'ranking/variants/{}': 'var_part var_pack var_template var_discount var_dominated var_role_cost',
}


class Frames:
    def __init__(self, d):
        f = pd.read_parquet(cache / f'day_{d}.parquet', columns=rawcols)
        n = sizes(f.search_id)
        s = n.cumsum() - n
        g = np.repeat(np.arange(len(n), dtype='i4'), n)
        self.n, self.s, self.g = n, s, g
        self.f = f
        self.q = f['query'].iloc[s].fillna('').to_numpy()
        self.titles = f.title.fillna('').to_numpy()
        self.cost = np.log1p(f.price.to_numpy())
        self.age = np.log1p(f.item_age_days.to_numpy())
        self.item = pd.factorize(f.item_id)[0]
        self.p = standard(f.pctr, n).clip(-4, 4)
        self.budget = f.price_vs_user_logcat_median_7d.fillna(4.0).to_numpy().clip(-4, 4)
        self.view = f.user_item_views_7d.fillna(0.0).to_numpy()
        self.pairs = list(links(f, s, g))
        self.match = {i: j for j, i, depth, pause in self.pairs}
        assert len(self.match) == len(self.pairs) == len({j for j in self.match.values()})

    def sl(self, k):
        return slice(self.s[k], self.s[k] + self.n[k])


@lru_cache(maxsize=60000)
def clean(title):
    return ' '.join(tokens(title))


def distance(a, b):
    return np.abs(a[:, None] - b[None, :])


def sim(a, b):
    return (process.cdist(a, b, scorer=fuzz.ratio, workers=1).astype('f') * 0.01) ** 3


def columns(d, idx):
    tab = []
    for group, names in other.items():
        frame = pd.read_parquet(cache / (group.format(d) + '.parquet'), columns=names.split())
        tab.append(frame.iloc[idx].reset_index(drop=True).astype('f'))
    return pd.concat(tab, axis=1)


def linkdata(d):
    fn = passages / f'current_{d}.parquet'
    if fn.exists():
        return
    a = Frames(d)
    f = a.f
    before = np.zeros(len(a.n), dtype=bool)
    assignments = np.zeros(len(a.n), dtype='i2')
    records = []
    ids = []
    for j, i, depth, pause in a.pairs:
        s, t = a.sl(j), a.sl(i)
        if depth == 1:
            fold = (int(j) * 53 + 73) % 5
        assignments[j] = fold
        before[j] = True
        text = [clean(w) for w in a.titles[s]]
        now = [clean(w) for w in a.titles[t]]
        shared = a.item[s, None] == a.item[None, t]
        repeat = shared.any(1)
        across = sim(text, now)
        price = distance(a.cost[s], a.cost[t])
        aligned = across * (0.25 + 0.75 * np.exp(-2.0 * price))
        q0 = clean(a.q[j])
        q1 = clean(a.q[i])
        extra = set(q1.split()) - set(q0.split())
        entered = np.array([len(extra & set(w.split())) for w in text]) / max(1, len(extra))
        level = np.array([fuzz.token_set_ratio(w, q1) for w in text]) * 0.01
        context = [
            pause,
            depth,
            a.n[i],
            a.q[i] == a.q[j],
            repeat.mean(),
            len(extra),
            a.cost[t].mean() - a.cost[s].mean(),
            a.age[t].mean() - a.age[s].mean(),
            a.cost[t].std(),
            a.cost[s].std(),
        ]
        rows = [
            repeat,
            shared @ a.p[t],
            np.where(repeat, shared @ a.p[t] - a.p[s], 0.0),
            aligned.max(1),
            aligned.mean(1),
            across.mean(1),
            price.min(1),
            price.mean(1),
            entered,
            level,
            (aligned @ a.p[t]) / (0.2 + aligned.sum(1)),
            a.cost[s] - a.cost[t].mean(),
            a.age[s] - a.age[t].mean(),
        ]
        records.append(np.column_stack([np.broadcast_to(context, (a.n[j], len(context))), *rows]).astype('f'))
        ids.append(np.arange(s.start, s.stop))
    idx = np.concatenate(ids)
    assert np.array_equal(np.sort(idx), np.flatnonzero(before[a.g]))
    label = (
        'pause depth newsize same frac additions shift_price shift_age newstd oldstd '
        'repeated repeated_p difference closest avg_align avg_words nearest_price avg_price '
        'added query_score latent price_shift age_shift'
    ).split()
    extra = pd.DataFrame(np.vstack(records), columns=label)
    del records
    x = columns(d, idx)
    cols = 'category pctr price item_age_days user_item_views_7d user_item_hours_since_view user_logcat_hours_since_view user_views_7d user_logcat_views_7d price_vs_user_logcat_median_7d'.split()
    base = f[cols].iloc[idx].reset_index(drop=True).astype('f')
    base['oldsize'] = a.n[a.g[idx]]
    base['z'] = a.p[idx].astype('f')
    features = pd.concat((base, x, extra), axis=1)
    features['fold'] = assignments[a.g[idx]]
    features['src'] = idx.astype('i4')
    assert features.columns.is_unique
    features.to_parquet(fn, index=False, compression='zstd')
    print('links', d, len(a.pairs), len(idx), float(extra.repeated.mean()), flush=True)


def train_prior(d, days):
    import lightgbm as lg

    records = []
    labels = []
    for k in days:
        feat = pd.read_parquet(passages / f'current_{k}.parquet')
        idx = feat.pop('src').to_numpy()
        y = pd.read_parquet(cache / f'day_{k}.parquet', columns=['target']).target.to_numpy()[idx]
        records.append(feat)
        labels.append(y)
    if d < 2:
        assert days == [d]
    x = pd.concat(records, ignore_index=True)
    split = x.pop('fold').to_numpy()
    y = np.concatenate(labels)
    del records, labels, feat
    p = {}
    params = dict(
        num_threads=2,
        learning_rate=0.087,
        num_leaves=13,
        min_data_in_leaf=200,
        feature_fraction=0.78,
        max_bin=63,
        lambda_l2=5.0,
        force_col_wise=True,
        verbosity=-1,
        objective='binary',
        seed=111,
    )
    for k in range(5) if d < 2 else [-1]:
        ok = split != k
        p[k] = lg.train(
            params, lg.Dataset(x.loc[ok], label=y[ok] > 0, weight=(1 + 0.75 * (y[ok] == 3))), num_boost_round=67
        )
    return p


def prior(d, models):
    feat = pd.read_parquet(passages / f'current_{d}.parquet')
    idx = feat.pop('src').to_numpy()
    split = feat.pop('fold').to_numpy()
    r = np.full(len(feat), np.nan, dtype='f')
    for key, model in models.items():
        ok = split == key if key >= 0 else np.ones(len(r), dtype=bool)
        r[ok] = model.predict(feat.loc[ok], raw_score=True, num_threads=2)
    assert np.isfinite(r).all()
    return idx, r


def trace(d, models):
    idx, scores = prior(d, models)
    a = Frames(d)
    score = np.full(len(a.g), np.nan)
    score[idx] = scores
    observed = active(d).index.to_numpy()
    live = np.zeros(len(a.n), dtype=bool)
    live[a.g[observed]] = True
    lead = (
        'linked depth same pause repeats prior_score prev_interest previous_p delta_p '
        'hidden text_bias price_bias mean_affinity max_affinity win_title win_price '
        'win_joint win_budget cover_shift terms_shift typical_price typical_age '
        'expected_p centered_p top_p top_seen opposite prior_visit old_bid anchor_same '
        'compete shape quality long_context widest price_jump age_jump switch'
    ).split()
    out = np.zeros((len(a.g), len(lead)), dtype='f')
    for j, i, depth, pause in a.pairs:
        if not live[i]:
            continue
        s, t = a.sl(j), a.sl(i)
        v = score[s]
        assert np.isfinite(v).all()
        p = np.exp(v - v.max())
        u = p / p.sum()
        px = np.exp(0.5 * a.p[s])
        px /= px.sum()
        titles = [clean(w) for w in a.titles[t]]
        old = [clean(w) for w in a.titles[s]]
        q = set(clean(a.q[i]).split())
        prev = set(clean(a.q[j]).split())
        left = [' '.join(t for t in doc.split() if t not in q) for doc in titles]
        right = [' '.join(t for t in doc.split() if t not in prev) for doc in old]
        words = sim(titles, old)
        extra = sim(left, right)
        extra[np.asarray(left) == ''] = 0.0
        extra[:, np.asarray(right) == ''] = 0.0
        close = np.exp(-2.5 * distance(a.cost[t], a.cost[s]))
        age = np.exp(-distance(a.age[t], a.age[s]))
        same = a.item[t, None] == a.item[None, s]
        joint = (0.5 * words + 0.5 * extra) * (0.35 + 0.65 * close)
        budget = np.exp(-distance(a.budget[t], a.budget[s]))
        weights = joint / (0.3 + joint.sum(1, keepdims=True))
        gains = np.exp(v) / (1 + np.exp(v))
        preference = np.array([len(set(w.split()) & (prev - q)) / max(1, len(prev - q)) for w in titles])
        now = a.p[t]
        repeated = same.any(1)
        center = v - v.mean()
        common = np.broadcast_to([1, depth, a.q[i] == a.q[j], pause], (a.n[i], 4))
        past = a.cost[s] @ u
        seen = a.view[s] > 0
        rows = [
            repeated,
            same @ gains,
            same @ center,
            same @ a.p[s],
            np.where(repeated, now - same @ a.p[s], 0.0),
            joint @ (u - px),
            words @ (u - px),
            close @ (u - px),
            joint.mean(1),
            joint.max(1),
            words @ u,
            close @ u,
            joint @ u,
            budget @ u,
            extra @ u,
            preference,
            -abs(a.cost[t] - past),
            age @ u,
            weights @ center,
            weights @ (center - 0.5 * a.p[s]),
            joint[:, np.argmax(v)],
            joint @ seen.astype(float),
            joint @ (0.5 * px - 0.5 * u),
            close @ seen.astype(float),
            extra @ px,
            same @ u,
            (joint * (a.p[s][None, :] > now[:, None])).sum(1),
            words.max(1),
            joint @ gains,
            weights @ (gains * v),
            joint.max(1) - joint.mean(1),
            a.cost[t] - past,
            a.age[t] - a.age[s] @ u,
            preference * (a.q[i] != a.q[j]),
        ]
        out[t] = np.column_stack((common, *rows))
    data = pd.DataFrame(out[observed], columns=lead)
    assert np.isfinite(data.to_numpy()).all()
    data.to_parquet(passages / f'trace_{d}.parquet', index=False, compression='zstd')
    print('ready', d, data.shape, data.linked.mean(), flush=True)


if __name__ == '__main__':
    for d in map(int, sys.argv[1:]):
        start = monotonic()
        for k in dayparts(d):
            linkdata(k)
            gc.collect()
        days = [d] if d < 2 else list(range(d - 1 if d < 5 else 5))
        models = train_prior(d, days)
        gc.collect()
        for k in dayparts(d):
            trace(k, models)
            gc.collect()
        print('time', d, round(monotonic() - start, 1), flush=True)

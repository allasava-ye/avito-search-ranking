import gc

import numpy as np
import pandas as pd
from common9 import Data, days, groups, norm, partition, prior, raw, train_days
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp, softmax

from metric import ideal, sizes

fields = (
    'category item_age_days price pctr user_logcat_median_view_price_7d user_logcat_views_7d user_item_views_7d '
    'user_logcat_hours_since_view user_history_present user_views_7d'
)


class Strategy:
    def __init__(self, k, base=None):
        f = raw(k, fields)
        n = sizes(f.search_id)
        s = n.cumsum() - n
        g = np.repeat(np.arange(len(n), dtype='i4'), n)
        c = groups(g, partition(k)[:, 0])
        self.n, self.s, self.g, self.c = n, s, g, c
        if k < 5:
            y = f.target.to_numpy(dtype='f8')
            self.u = y / ideal(y, n)[g]
        if base is None:
            base = norm(np.load(prior / f'proxy_{k}.npy'), n) if k < 2 else Data(k).z
        self.z = base

        def avg(v):
            return np.add.reduceat(v, s) / n

        def std(v):
            return np.sqrt(avg((v - avg(v)[g]) ** 2))

        def top(v):
            return np.maximum.reduceat(v, s)

        def low(v):
            return np.minimum.reduceat(v, s)

        def z(v):
            return norm(v, n).clip(-2.8, 2.8)

        def lead(v):
            no = pd.Series(v).groupby(g, sort=False).rank(method='average').to_numpy()
            return np.exp((1.0 - no) * 0.5)

        def col(key):
            return f[key].fillna(0.0).to_numpy('f8')

        cost = np.log1p(col('price'))
        age = col('item_age_days') - 0.125
        fresh = np.log1p(age.clip(0))
        ctr = col('pctr')
        p = z(ctr)
        value = z(cost)
        new = -z(fresh)
        med = np.log1p(col('user_logcat_median_view_price_7d'))
        valid = med > 0
        count = col('user_logcat_views_7d')
        views = col('user_item_views_7d')
        prev = col('user_logcat_hours_since_view') / 24.0
        valid_age = (prev > 0) & (age < prev)
        personal = z(np.abs(cost - med) * valid)
        x = (
            pd.read_parquet(
                prior / f'features_{k}.parquet',
                columns=(
                    'cross sem_cos txt_tri txt_num_cover w_precision txt_count nb_peer_p time_repeat path_steps '
                    'path_prior txt_qlen txt_qnum txt_compact'
                ).split(),
            )
            .astype('f8')
            .fillna(0.0)
        )
        quality = z(z(x.cross) + z(x.sem_cos) + z(x.txt_tri) + z(x.w_precision) + 0.4 * z(x.txt_num_cover))
        peer = z(x.nb_peer_p)
        strength = std(ctr)
        span = std(cost)
        common = z(np.bincount(c)[c])
        wins = np.empty(len(g), dtype='f')
        losses = np.empty(len(g), dtype='f')
        for length in np.unique(n):
            pos = s[n == length]
            for t in range(0, len(pos), 128):
                ids = pos[t : t + 128, None] + np.arange(length)

                def diff(v, ids=ids):
                    return v[ids][:, :, None] - v[ids][:, None, :]

                dp, da, dq, dr = diff(cost), diff(fresh), diff(quality), diff(p)
                similar = diff(c) == 0
                better = (dp <= 0) & (da <= 0) & (dq >= -0.3) & (dr >= -0.3) & ((dp < -0.045) | (da < -0.06))
                w = 0.15 + 0.85 * similar
                wins[ids] = np.log1p((better * w).sum(-1))
                losses[ids] = np.log1p((better * w).sum(-2))
        dom = wins - losses
        experts = np.column_stack(
            [
                np.zeros(len(g)),
                -0.6 * value + 0.9 * lead(cost),
                0.6 * value + 0.9 * lead(-cost),
                0.4 * new + 1.4 * lead(fresh) + valid_age * 0.4,
                2.0 * lead(fresh) * (p < 0) - 0.5 * x.time_repeat,
                -personal * 0.9 + 0.35 * z(views),
                0.7 * p + 0.3 * peer,
                0.5 * common + 0.5 * peer,
                -0.75 * common,
                0.9 * quality,
                0.8 * z(dom),
            ]
        )
        self.e = experts.astype('f')
        h = dict(
            n=n,
            minprice=low(cost),
            maxprice=top(cost),
            range=top(cost) - low(cost),
            stdprice=span,
            tight=span < 0.16,
            new=low(fresh),
            age=avg(fresh),
            old=top(fresh),
            stdage=std(fresh),
            young=avg(age < 1.0),
            week=avg(age < 7.0),
            recent=avg(valid_age),
            prior=np.log1p(top(count)),
            views=top(views),
            med=avg(med),
            gap=avg((med - cost) * valid),
            variation=avg(np.abs(med - cost) * valid),
            match=avg(x.txt_tri.to_numpy()),
            cross=avg(x.cross.to_numpy()),
            maxsim=top(x.sem_cos.to_numpy()),
            qlen=x.txt_qlen.to_numpy()[s],
            qnum=x.txt_qnum.to_numpy()[s],
            compact=x.txt_compact.to_numpy()[s],
            probability=avg(ctr),
            spread=strength,
            ratio=strength / avg(ctr).clip(0.01),
            pprice=avg(value * p),
            page=avg(new * p),
            qprice=avg(quality * value),
            matchp=avg(quality * p),
            budget=avg(personal * p),
            newcost=avg(value * new),
            depth=x.path_steps.to_numpy()[s],
            supply=avg(np.bincount(c)[c]),
            ageout=top(new),
            costout=top(value),
            bargain=low(value),
            repeat=avg(x.time_repeat.to_numpy()),
            density=std(dom),
        )
        for i in [30, 35, 50]:
            h['size' + str(i)] = n == i
        self.h = pd.DataFrame(h).fillna(0.0).to_numpy('f8')
        self.cat = col('category')[s].astype('i4')

    def gating(self, mu, sd):
        x = ((self.h - mu) / sd).clip(-2.5, 2.5)
        cat = np.eye(512)[self.cat]
        return np.column_stack([np.ones(len(x)), x * 0.27, cat * 1.6])

    def likelihood(self):
        z = 0.53 * self.z[:, None] + self.e
        return z - np.log(np.add.reduceat(np.exp(z), self.s, axis=0))[self.g]

    def choice(self):
        lp = self.likelihood()
        lp = lp - lp[:, :1]
        return np.add.reduceat(lp * self.u[:, None], self.s, axis=0)

    def predict(self, weights):
        lp = self.likelihood()
        ratio = lp - lp[:, :1]
        mean = np.log((np.exp(ratio) * weights[self.g]).sum(1))
        return mean


def fit(train):
    x = np.concatenate([a.h for a in train])
    mu, sd = x.mean(0), x.std(0).clip(0.015)
    h = np.vstack([a.gating(mu, sd) for a in train])
    t = np.vstack([a.choice() for a in train])
    bases = np.array([0.56, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04])
    b = np.log(bases)
    keep = np.abs(h).sum(0) > 0
    z = np.ascontiguousarray(h[:, keep])

    def objective(w):
        p = w.reshape(z.shape[1], -1)
        logp = log_softmax(z @ p + b, axis=1)
        posterior = softmax(logp + t, axis=1)
        loss = -logsumexp(logp + t, axis=1).sum() + 20.0 * w @ w
        gradient = z.T @ (np.exp(logp) - posterior)
        return loss, gradient.ravel() + 40.0 * w

    opt = minimize(
        objective, np.zeros(z.shape[1] * t.shape[1]), method='L-BFGS-B', jac=True, options={'maxiter': 55}
    )
    return mu, sd, keep, b, opt.x.reshape(z.shape[1], -1)


def predict(params, x):
    mu, sd, keep, b, w = params
    weight = softmax(x.gating(mu, sd)[:, keep] @ w + b, axis=1)
    static = softmax(w[0] + b)
    return x.predict(weight) - x.predict(np.broadcast_to(static, weight.shape))


def intent(l):
    params = fit([Strategy(k) for k in train_days(l.d)])
    gc.collect()
    parts = []
    cursor = 0
    for k in days(l.d):
        m = len(raw(k))
        x = Strategy(k, l.z[cursor : cursor + m])
        parts.append(predict(params, x))
        cursor += m
    return np.concatenate(parts).astype('f').astype('f8')

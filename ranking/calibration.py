import numpy as np
import pandas as pd
import pyarrow as pa

from blend_v2 import fallback, network, predict, trees
from compare import rows
from metric import ideal
from prepare import cache
from ranking import test_days
from ranking.history import rel


def features(day, frame, n, base, pred):
    end = day - 2 if day < 5 else 4
    days = [day] if day < 5 else test_days
    keep = slice(None)
    if day < 5:
        raw = pd.read_parquet(cache / f'day_{day}.parquet', columns=['search_id', 'target'])
        keep = raw.groupby('search_id', sort=False).target.transform('max') > 0

    def load(pattern, fields):
        pieces = [pd.read_parquet(cache / pattern.format(d), columns=fields.split()) for d in days]
        return pd.concat(pieces, ignore_index=True).loc[keep]

    def relative(series):
        return rel(series, n)

    neighbors = load('ranking/neighbors/{}.parquet',
                     'nb_peer_p nb_pressure nb_popular_shape nb_popular_price nb_seen_product')
    local = load('v2/group/{}.parquet', 'g_p_local g_revisit')
    signals = load('x_{}.parquet', 'pctr txt_tri prob_rank')
    match = relative(load('v2/cross/{}.parquet', 'cross').cross)
    minutes = load('v2/exposure/{}.parquet', 'exp_local_minutes').exp_local_minutes
    net = network(end, day, n, 'exposure_cross')
    tree = trees(end, day, n)
    plain = frame.category.isin(fallback).to_numpy()
    repeat = (frame.exp_local_count > 0).to_numpy(dtype=float)
    peer = relative(neighbors.nb_peer_p)
    price = relative(local.g_p_local)
    high = np.clip(pred - 1, 0, 1)
    low = np.clip(-pred, 0, 1)
    cols = [
        pred, base - pred, net - pred, tree - pred, relative(signals.pctr), repeat,
        (minutes.fillna(99) < 2).to_numpy(dtype=float), repeat * (1 - frame.exp_local_overlap.to_numpy()),
        plain * (net - base), plain * (tree - base), relative(local.g_revisit), peer, price, match,
        relative(neighbors.nb_popular_price), relative(neighbors.nb_pressure), relative(neighbors.nb_seen_product),
        relative(neighbors.nb_popular_shape), relative(signals.txt_tri), relative(frame.user_item_views_7d), high, low
    ]
    for values in (peer, price, match, relative(signals.prob_rank)):
        cols.extend([values * high, values * low])
    return np.stack(cols, axis=1, dtype='f'), match


def statistics(y, n, pred, x, split):
    starts = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    gain = y / ideal(y, n)[group]
    prob = np.exp(pred * .5)
    prob /= np.add.reduceat(prob, starts)[group]
    weight = np.add.reduceat(gain, starts)[group] * prob
    grad = np.add.reduceat(x * (gain - weight)[:, None], starts, axis=0)
    center = np.add.reduceat(x * prob[:, None], starts, axis=0)
    z = ((x - center[group]) * np.sqrt(weight)[:, None]).astype('f')
    folds = []
    for i in range(5):
        mask = split == i
        part = z[mask[group]]
        folds.append((grad[mask].sum(axis=0), part.T @ part, mask.sum()))
    return folds


def combine(parts):
    return tuple(map(sum, zip(*parts)))


def coefficients(parts):
    grad, hessian, count = combine(parts)
    penalty = count / 6000 * 1800
    return np.linalg.solve(hessian + np.eye(len(grad)) * penalty, grad)


def calibrate(day, history):
    frame, n, base, pred = predict(day - 2 if day < 5 else 4, day)
    rows.cache_clear()
    x, match = features(day, frame, n, base, pred)
    if day < 5:
        query = frame['query'].iloc[n.cumsum() - n].fillna('').str.lower().str.replace('ё', 'е')
        query = query.str.split().str.join(' ')
        split = pd.util.hash_pandas_object(query, index=False).to_numpy() % 5
        folds = statistics(frame.target.to_numpy(), n, pred, x, split)
        history[day] = combine(folds)
    if day < 4:
        delta = np.empty(len(pred))
        for i in range(5):
            valid = np.repeat(split == i, n)
            delta[valid] = x[valid] @ coefficients(folds[:i] + folds[i + 1:])
    else:
        source = [history[2]] if day == 4 else history.values()
        delta = x @ coefficients(source)
    return pred + .5 * delta + .1 * match


def main():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    output = cache / 'ranking/calibrated'
    output.mkdir(parents=True, exist_ok=True)
    history = {}
    for day in (2, 3, 4, 8):
        scores = calibrate(day, history)
        assert np.isfinite(scores).all()
        np.save(output / f'{day}.npy', scores)
        print(day, len(scores))


if __name__ == '__main__':
    main()

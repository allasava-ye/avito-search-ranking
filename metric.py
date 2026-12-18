import numpy as np
import pandas as pd


discount = 1 / np.log2(np.arange(2, 12))


def reference(frame):
    values = {}
    for key, group in frame.groupby('search_id', sort=True):
        if not group.target.max():
            continue
        ranked = group.sort_values(['score', 'item_id'], ascending=[False, True])
        weights = discount[:len(group)]
        ideal = np.sort(group.target.to_numpy())[::-1][:10]
        values[key] = (ranked.target.to_numpy()[:10] @ weights) / (ideal @ weights)
    return pd.Series(values, dtype=float)


def sizes(ids):
    starts = np.flatnonzero(ids.ne(ids.shift()).fillna(True).to_numpy())
    return np.diff(np.r_[starts, len(ids)]).astype('int32')


def ideal(y, lengths):
    starts = np.cumsum(lengths) - lengths
    n3 = np.add.reduceat((y == 3).astype(int), starts)
    pos = np.add.reduceat((y > 0).astype(int), starts)
    prefix = np.r_[0, discount.cumsum()]
    return prefix[pos.clip(max=10)] + 2 * prefix[n3.clip(max=10)]


def evaluate(y, lengths, scores):
    assert len(y) == len(scores) == lengths.sum() and np.isfinite(scores).all()
    idcg = ideal(y, lengths)
    result = np.full(len(lengths), np.nan)
    start = np.cumsum(lengths) - lengths
    for n in np.unique(lengths):
        valid = (lengths == n) & (idcg > 0)
        if not valid.any():
            continue
        idx = start[valid, None] + np.arange(n)
        order = np.argsort(-scores[idx], axis=1, kind='stable')[:, :10]
        top = np.take_along_axis(idx, order, axis=1)
        result[valid] = (y[top] @ discount[:n]) / idcg[valid]
    return result


def ndcg(frame):
    ordered = frame.sort_values(['search_id', 'item_id'])
    lengths = sizes(ordered.search_id)
    values = evaluate(ordered.target.to_numpy(), lengths, ordered.score.to_numpy())
    return pd.Series(values, index=ordered.search_id.unique()).dropna()


def check():
    rng = np.random.default_rng(42)
    cases = [[0], [1], [1, 3], [0, 1], [0, 3], [0] * 9 + [3],
             [0] * 10 + [1], [1, 3, 3, 0], [1, 3] * 9]
    cases += [rng.choice([0, 1, 3], n).tolist() for n in rng.integers(1, 101, 80)]
    frame = pd.DataFrame([(i, f'{j:03}', y, 0 if i < 9 else rng.integers(-2, 3))
                          for i, labels in enumerate(cases) for j, y in enumerate(labels)],
                         columns=['search_id', 'item_id', 'target', 'score'])
    got = ndcg(frame.sample(frac=1, random_state=5))
    assert 0 not in got
    np.testing.assert_allclose(got.loc[1:6], [1, .79670758, discount[1], discount[1], discount[9], 0])
    np.testing.assert_allclose(got, reference(frame))
    np.testing.assert_allclose(ndcg(frame.assign(score=frame.target)), 1)
    real = pd.read_parquet('.cache/day_0.parquet', columns=['search_id', 'item_id', 'pctr', 'target'])
    real = real[real.search_id.isin(real.search_id.unique()[:800])].rename(columns={'pctr': 'score'})
    np.testing.assert_allclose(ndcg(real.sample(frac=1, random_state=9)), reference(real))


if __name__ == '__main__':
    check()
    for day in range(5):
        d = pd.read_parquet(f'.cache/day_{day}.parquet', columns=['search_id', 'target', 'pctr'])
        y, group = d.target.to_numpy(), sizes(d.search_id)
        for label, scores in [('равные', np.zeros(len(y))), ('pctr', d.pctr.to_numpy())]:
            values = evaluate(y, group, scores)
            print(day, label, np.isfinite(values).sum(), round(np.nanmean(values), 8))

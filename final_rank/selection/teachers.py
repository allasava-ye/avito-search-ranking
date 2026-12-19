import sys

import lightgbm as lgb
from base6 import file, ideal, norm_query, np, pd
from data import single


def build(d):
    f, n, x = single(d)
    s = n.cumsum() - n
    y = f.target.to_numpy()
    g = np.repeat(np.arange(len(n)), n)
    q = norm_query(f['query'].iloc[s])
    fold = pd.util.hash_pandas_object(q, index=False).to_numpy()[g] % 4
    truth = y / ideal(y, n)[g]
    pred = np.zeros(len(y))
    pars = dict(
        objective='cross_entropy',
        num_leaves=14,
        min_data_in_leaf=150,
        learning_rate=0.087,
        max_bin=63,
        feature_fraction=0.71,
        force_col_wise=True,
        verbosity=-1,
        num_threads=2,
        seed=423,
        lambda_l2=2.0,
    )
    for k in range(4):
        train = fold != k
        m = lgb.train(pars, lgb.Dataset(x.loc[train], label=truth[train]), num_boost_round=77)
        pred[~train] = m.predict(x.loc[~train], raw_score=True, num_threads=1)
    assert np.isfinite(pred).all()
    np.save(file(d), pred)


if __name__ == '__main__':
    for d in map(int, sys.argv[1:]):
        build(d)

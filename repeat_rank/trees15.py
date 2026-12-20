import sys
import numpy as np
import pandas as pd
from market15 import labels, root, split, evaluate, ideal

def loadx(days):
    return pd.concat([pd.read_parquet(root / f'market_{d}.parquet') for d in days],ignore_index=True)

def result(name, d, z, yt, nt):
    assert len(z) == len(yt) and np.isfinite(z).all()
    np.save(root / f'{name}_{d}.npy', z.astype('f'))
    if d < 5:
        v = evaluate(yt,nt,z)
        print(d,name,round(v.mean(),8),(v>0).sum(),flush=True)

def fit(d, methods):
    import lightgbm as lgb
    train, test = split(d)
    y, n = labels(train)
    yt, nt = labels(test)
    u = y / np.repeat(ideal(y,n), n)
    x = loadx(train)
    s = np.ascontiguousarray(x.to_numpy())
    del x
    for method in methods:
        config = dict(verbosity=-1, learning_rate=.055, num_leaves=21, min_data_in_leaf=200,
                      num_threads=2, seed=311, lambda_l2=3, max_bin=85, feature_fraction=.82,
                      deterministic=True, force_col_wise=True, bagging_freq=1, bagging_fraction=.86)
        params = dict(label=u)
        if method in ['lambdarank','rank_xendcg']:
            params = dict(label=y,group=n)
            config.update(objective=method, label_gain=[0,1,2,3], lambdarank_truncation_level=11)
        elif method == 'click':
            params = dict(label=(y>0).astype(int))
            config.update(objective='binary')
        else:
            config.update(objective='cross_entropy')
        model = lgb.train(config, lgb.Dataset(s, **params), num_boost_round=180)
        chunks = []
        for j in test:
            v = loadx([j])
            chunks.append(np.array([model.predict(v,num_iteration=k,raw_score=True,num_threads=2)
                                    for k in (65,115,180)],dtype='f'))
        for k,z in zip((65,115,180),np.hstack(chunks)):
            result(method + str(k), d, z, yt, nt)

if __name__ == '__main__':
    for d in map(int,sys.argv[1].split(',')):
        fit(d, sys.argv[2:])

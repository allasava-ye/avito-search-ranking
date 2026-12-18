import sys
import time

import numpy as np
from catboost import CatBoostRanker, CatBoostClassifier, Pool

from compare import mix, rows, normal
from choice import models
from metric import evaluate, ideal
from refine import work, sample
from train import splits


def fit(end, day, methods):
    block = 'slim+text+group+exposure'
    x, train, n = sample(range(end+1), end, block)
    v, valid, m = sample([day], end, block)
    assert rows(end, day)[0].equals(valid)
    out = work / f'pred/{end}_{day}'
    out.mkdir(exist_ok=True, parents=True)
    y = train.target.to_numpy()
    gain = y / np.repeat(ideal(y, n), n)
    g = np.repeat(np.arange(len(n)), n)
    for frame in [x, v]:
        frame['category'] = frame.category.astype('int32')
    base = mix(end, day, models) / 3
    for name in methods:
        if (out / f'{block}_{name}_42.npz').exists():
            continue
        start = time.monotonic()
        pair = name == 'YetiRankPairwise'
        classifier = name == 'CrossEntropy'
        features = [c for c in x if c != 'category'] if pair else list(x)
        cats = [] if pair else ['category']
        pool = Pool(v[features], cat_features=cats, thread_count=3)
        steps = [10, 20, 30] if pair else [50, 90, 130]
        params = dict(iterations=steps[-1], depth=5 if pair else 6, learning_rate=.1,
                      border_count=32 if pair else 64, one_hot_max_size=1 if pair else 50, task_type='CPU',
                      thread_count=3, verbose=False, random_seed=42, l2_leaf_reg=6,
                      allow_writing_files=False, random_strength=.25)
        if classifier:
            model = CatBoostClassifier(loss_function=name, **params)
        else:
            loss = name + ':permutations=2' if pair else name
            model = CatBoostRanker(loss_function=loss, **params)
        data = Pool(x[features], y if pair else gain, group_id=g, cat_features=cats, thread_count=3)
        model.fit(data)
        scores = {}
        for step in steps:
            kwargs = {'prediction_type': 'RawFormulaVal'} if classifier else {}
            p = model.predict(pool, ntree_end=step, thread_count=3, **kwargs)
            scores[str(step)] = p.astype('f')
            label = valid.target.to_numpy()
            print(day, name, step, round(evaluate(label, m, p).mean(), 7),
                  round(evaluate(label, m, 2 * base + normal(p, m)).mean(), 7),
                  round(time.monotonic()-start, 1), flush=True)
        np.savez(out / f'{block}_{name}_42.npz', **scores)
        del model, data


if __name__ == '__main__':
    for end, day in splits['dev']:
        fit(end, day, sys.argv[1:] or ['CrossEntropy', 'QueryRMSE', 'YetiRankPairwise'])

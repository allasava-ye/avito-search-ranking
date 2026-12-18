import numpy as np

from metric import ideal


def predict(x, y, n, v, method, steps, seed, threads):
    if method == 'xgb':
        import xgboost as xgb
        params = dict(objective='rank:ndcg', ndcg_exp_gain=False, lambdarank_pair_method='topk',
                      lambdarank_num_pair_per_sample=10, tree_method='hist', max_depth=5,
                      max_bin=128, min_child_weight=5, colsample_bytree=.85, learning_rate=.07,
                      reg_lambda=6, nthread=threads, seed=seed)
        train = xgb.QuantileDMatrix(x, label=y, group=n, max_bin=128, nthread=threads)
        model = xgb.train(params, train, num_boost_round=steps[-1])
        for step in steps:
            yield model.inplace_predict(v, iteration_range=(0, step))
        return

    from catboost import CatBoostRanker, CatBoostRegressor, Pool

    params = dict(iterations=steps[-1], depth=6, learning_rate=.095, l2_leaf_reg=6,
                  random_seed=seed, border_count=64, thread_count=threads, verbose=False,
                  allow_writing_files=False, random_strength=.35, one_hot_max_size=50)
    x = x.assign(category=x.category.astype('int32'))
    v = v.assign(category=v.category.astype('int32'))
    groups = np.repeat(np.arange(len(n)), n)
    if method == 'catreg':
        label = y / np.repeat(ideal(y, n), n)
        model = CatBoostRegressor(loss_function='RMSE', **params)
    else:
        label = y
        loss = 'YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition;permutations=3'
        if method == 'softmax':
            params['leaf_estimation_iterations'] = 1
            loss = 'QuerySoftMax'
            label = y / np.repeat(ideal(y, n), n)
        model = CatBoostRanker(loss_function=loss, eval_metric='NDCG:top=10;type=Base;denominator=LogPosition',
                               **params)
    model.fit(Pool(x, label=label, group_id=groups, cat_features=['category'], thread_count=threads))
    valid = Pool(v, cat_features=['category'], thread_count=threads)
    for step in steps:
        yield model.predict(valid, ntree_end=step, thread_count=threads)

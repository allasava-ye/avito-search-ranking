import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDRegressor
from threadpoolctl import threadpool_limits

from metric import sizes
from prepare import cache, keys
from ranking import test_days

folder = cache / 'ranking/value'
fields = keys + ['title', 'price', 'category', 'pctr']
folds = 3
vectorizer = HashingVectorizer(n_features=2 ** 20, token_pattern=r'(?u)\b\w+\b',
                               ngram_range=(1, 2), lowercase=False, dtype=np.float32)


def model(seed):
    return SGDRegressor(loss='huber', epsilon=1., learning_rate='constant', eta0=.065,
                        alpha=.000008, fit_intercept=False, random_state=np.random.RandomState(seed))


def targets(raw, group):
    price = np.log(raw.price.where(raw.price > 0))
    relative = price - price.groupby(group).transform('median')
    p = raw.pctr.groupby(group)
    z = ((raw.pctr - p.transform('mean')) / p.transform('std').clip(lower=.005)).fillna(0)
    y = np.column_stack((relative.fillna(0), z.clip(-4, 4))).astype('f')
    return y, price.notna().to_numpy(dtype='f')


def process(day, models, train=False):
    raw = pd.read_parquet(cache / f'day_{day}.parquet', columns=fields)
    assert raw.search_id.is_monotonic_increasing
    assert not (raw.search_id.eq(raw.search_id.shift()) & raw.item_id.le(raw.item_id.shift())).any()
    n = sizes(raw.search_id)
    group = np.repeat(np.arange(len(n)), n)
    split = pd.util.hash_pandas_object(raw.item_id, index=False).to_numpy() % folds
    clean = raw.title.fillna('').str.lower().str.replace('ё', 'е').str.replace('[скрыто]', '', regex=False)
    codes, titles = pd.factorize('cat' + raw.category.astype('str') + ' ' + clean, sort=False)
    x = vectorizer.transform(titles)[codes]
    out = np.empty((len(raw), 2), dtype='f')
    if train:
        y, weights = targets(raw, group)
    for k, heads in enumerate(models):
        if train:
            other = np.flatnonzero(split != k)
            z = x[other]
            for i, head in enumerate(heads):
                truth = y[other, i]
                weight = weights[other] if i == 0 else None
                for _ in range(3):
                    head.partial_fit(z, truth, sample_weight=weight)
            del z
        hold = np.flatnonzero(split == k)
        z = x[hold]
        for i, head in enumerate(heads):
            out[hold, i] = head.predict(z)
        del z
    assert np.isfinite(out).all()
    rank = pd.Series(out[:, 1]).groupby(group).rank(pct=True)
    frame = pd.DataFrame({'val_typical': out[:, 0], 'val_interest_rank': rank}, dtype='float32')
    path = folder / (f'train_{day}.parquet' if train else f'{day}.parquet')
    frame.to_parquet(path, index=False, compression='zstd')
    print(path, len(frame))


def main():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    folder.mkdir(exist_ok=True, parents=True)
    models = [(model(43 + 3 * k), model(44 + 3 * k)) for k in range(folds)]
    with threadpool_limits(limits=1):
        for day in range(5):
            process(day, models, train=True)
            if day < 3:
                process(day + 2, models)
        for day in test_days:
            process(day, models)


if __name__ == '__main__':
    main()

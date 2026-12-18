import numpy as np

from prepare import cache
from train import dataset, fit, columns, history, run


def check(end, day, block, step):
    x, train, n = dataset(range(end + 1), end, block)
    v, valid, m = dataset([day], end, block)
    folder = cache / f'{end}_{day}'
    y = train.target.to_numpy()
    for cut in ['notext', 'nohist', 'noprob', 'nocost', 'noage', 'notime', 'relative', 'masked']:
        use = columns(x, cut)
        test = v[use]
        if cut == 'masked':
            test = test.copy()
            mask = np.random.default_rng(42).random(len(m)) < .4
            test.loc[np.repeat(mask, m), [c for c in test if c.startswith(history)]] = np.nan
        fit(x[use], y, n, test, valid, m, folder, day, block + '+' + cut, ['ce'], [step], 42)


if __name__ == '__main__':
    check(1, 3, 'slim+idf+semantic+local', 65)
    run(1, 3, 'withday+idf+semantic+local', ['ce'], [65], 42)

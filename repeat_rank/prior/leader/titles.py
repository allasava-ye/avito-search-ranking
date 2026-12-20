import numpy as np
import pandas as pd

from final_rank.foundation.common import standard
from prepare import cache
from ranking import test_days


def context(day, n, position):
    days = [day] if day < 5 else test_days
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    slots = start[:, None] + np.minimum(np.arange(5), n[:, None] - 1)
    top = np.lexsort((position, group))[slots]
    prior = standard(np.load(cache / f'step5/new_{day}.npy'), n)
    base = prior[np.lexsort((-prior, group))[slots]]

    def read(name, columns):
        return pd.concat([pd.read_parquet(cache / f'step6/{name}_{d}.parquet', columns=columns.split())
                          for d in days], ignore_index=True).fillna(0.)

    def norm(x):
        return standard(x.to_numpy('f'), n).clip(-3, 3)[top].astype('f')

    def any_item(x):
        return np.maximum.reduceat(x.to_numpy(), start)[:, None] > 0

    data = read('features', 'user_item_views_7d user_logcat_views_7d txt_orig txt_new txt_qnum txt_exact var_dominated')
    seen = any_item(data.user_item_views_7d)
    known = any_item(data.user_logcat_views_7d)
    match = norm(read('tags', 'matched').matched)
    alternative = norm(read('peers', 'alt_match').alt_match)
    history = np.where(seen, match, np.where(known, norm(data.txt_orig), -norm(data.txt_new)))
    related = -np.where(any_item(data.txt_qnum), norm(data.txt_exact), alternative)
    variants = -any_item(data.txt_exact).astype('f') * norm(data.var_dominated)
    return base, history, related, variants


def choose(n, position, data, scale=1., margin=.1):
    base, *signals = data
    valid = np.arange(5) < n[:, None]
    row = np.arange(len(n))
    result = np.zeros(len(n), dtype=int)
    for signal in signals:
        value = base + .2 * scale * signal
        best = np.where(valid, value, -np.inf).argmax(1)
        use = (result == 0) & (value[row, best] - value[:, 0] > margin)
        result[use] = best[use]
    return result

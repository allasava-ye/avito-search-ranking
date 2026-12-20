from pathlib import Path
import sys

import numpy as np
import pandas as pd

from market15 import source
from metric import evaluate
from rank15 import ranks
from rank21 import environment, fit_final, fit_rank21, holdout21, lookup, prepare, prior14, rank_all21


folder = Path('.cache/seventh_step')


def adjust(scores, original, prior, lengths, flags):
    delta = 0.5 * np.log(original / prior)
    crossing = (original <= 10) != (prior <= 10)
    change = np.where(crossing, 0.7 * delta.clip(-0.35, 0), 0.1 * delta)
    earlier = np.repeat(flags == 1, lengths)
    anchor = -0.5 * np.log(prior)
    return scores + change - 0.25 * (scores - anchor) * earlier


def order(day, base, models, inputs, mask, key='full'):
    data, study, prior = inputs
    h = prepare(data, day, base, key)
    before, initial, correction = rank_all21(h, day, prior, study, mask, models)
    scores = initial + correction
    np.testing.assert_array_equal(before, ranks(scores, h['n']))
    current = adjust(scores, h['a'][:, 3].astype(int), prior[h['rows']].astype(int), h['n'], h['flag'])
    assert np.isfinite(current).all()
    return h, before, ranks(current, h['n'])


def inputs(day, base):
    return environment(day, base), lookup(day), prior14(day)


def check(base, models):
    import data20
    from check_context import quotas24, sample

    seed = 4673819
    data20.build(4, data20.init(), [(seed, 3)], sampler=sample)
    batch = inputs(4, base)
    parts = []
    for i, mask in enumerate(quotas24(seed)):
        h, old, new = order(4, base, models, batch, mask, f'{seed}_{i}')
        a = evaluate(h['y'], h['n'], -old.astype(float))
        b = evaluate(h['y'], h['n'], -new.astype(float))
        parts.append(
            dict(rep=1 + i % 3, day=8 + i // 3, total=mask.sum(), active=len(a), v5=a.mean(), v7=b.mean())
        )
    table = pd.DataFrame(parts)
    for _, part in table.groupby('rep'):
        assert part.total.sum() == 29368 and part.active.sum() == 10466
    table['delta'] = table.v7 - table.v5
    table.to_csv(folder / 'check.csv', index=False, float_format='%.9f')
    print('ndcg', np.average(table[['v5', 'v7']], weights=table.active, axis=0))


def main():
    folder.mkdir(exist_ok=True, parents=True)
    models = fit_rank21(holdout21())
    base = fit_final()
    frames = []
    for day in range(8, 13):
        batch = inputs(day, base)
        mask = np.ones(len(batch[1][0]), bool)
        h, old, new = order(day, base, models, batch, mask)
        f = source(day, ['search_id', 'item_id'])
        f['score'] = 101 - new
        frames.append(f)
        print(day, len(h['n']), ((new == 1) & (old != 1)).sum(), flush=True)
    pd.concat(frames, ignore_index=True).to_csv(folder / 'choice.csv', index=False)
    if '--check' in sys.argv:
        check(base, models)


if __name__ == '__main__':
    main()

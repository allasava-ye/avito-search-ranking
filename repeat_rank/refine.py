import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import data20
import events
import guard
import sequence
from market15 import source
from metric import evaluate
from rank15 import ranks
from rank21 import fit_final, fit_rank21, holdout21, prepare, rank_all21

seed = 539137
folder = sequence.folder


def combine(z, prior, old, n, flag, e, q, shift):
    z7 = guard.adjust(z, old, prior, n, flag)
    s = n.cumsum() - n

    def center(v):
        return v - (np.add.reduceat(v, s) / n).repeat(n)

    base = z + 0.5 * np.log(prior)
    dn = center(e - base)
    dt = center(q - base)
    u = np.where(np.sign(dn) == np.sign(dt), np.sign(dn) * np.minimum(abs(dn), abs(dt)), 0)
    use = (flag == 3).repeat(n)
    out = z7 + 0.12 * (u + center(shift)) * use
    assert np.isfinite(out).all()
    return z7, out


def rank(h, d, prior, study, mask, ranker, model, context):
    net, trees, old = model
    raw, scene, x = context
    before, initial, delta = rank_all21(h, d, prior, study, mask, ranker)
    n = h['n']
    dyn, names = events.features(scene, mask)
    shift = events.shifts(raw[h['rows']], dyn, names, old)
    e, q = sequence.predict(x, mask, net, trees, n)
    z = initial + delta
    np.testing.assert_array_equal(before, ranks(z, n))
    z7, out = combine(z, prior[h['rows']].astype(int), h['a'][:, 3].astype(int), n, h['flag'], e, q, shift)
    return z, z7, out


def plans(n, query):
    rng = np.random.default_rng(seed)
    for k in range(4):
        order = rng.permutation(len(n))
        limits = np.cumsum([0, *np.roll([5965, 6255, 5414, 6107, 5627], k)[:3]])
        for i, j in zip(limits[:-1], limits[1:]):
            mask = np.zeros(len(n), bool)
            mask[order[i:j]] = True
            yield 'sample', mask
    codes = pd.factorize(query)[0]
    group = (rng.uniform(size=codes.max() + 1)[codes] * 3).astype(int)
    for i in range(3):
        yield 'group', group == i


def inputs(d):
    return events.static(d), events.material(d), sequence.data(d)


def check(base, ranker, old, weights):
    x = sequence.data(4)
    t = pd.read_parquet('.cache/day_4.parquet', columns=['query'])
    q = t['query'].iloc[x['s']].fillna('').str.lower().str.split().str.join(' ')
    masks = list(plans(x['n'], pd.util.hash_pandas_object(q, index=False).to_numpy()))
    data20.build(4, data20.init(), [(seed, 3)], sampler=lambda *_: (m for _, m in masks))
    batch, study, prior = guard.inputs(4, base)
    model = (*sequence.load(4, weights), old)
    context = inputs(4)
    rows = []
    for i, (tag, mask) in enumerate(masks):
        key = f'{seed}_{i}'
        h = prepare(batch, 4, base, key)
        forecasts = rank(h, 4, prior, study, mask, ranker, model, context)
        scores = [evaluate(h['y'], h['n'], v) for v in forecasts]
        row = pd.DataFrame(
            dict(part=tag, key=key, idx=h['rows'][h['s']], v5=scores[0], v7=scores[1], new=scores[2])
        )
        rows.append(row)
    all_scores = pd.concat(rows)
    names = ['v5', 'v7', 'new']
    summary = all_scores.groupby(['part', 'key'], sort=False)[names].mean()
    summary['active'] = all_scores.groupby(['part', 'key']).size()
    summary.to_csv(folder / 'check.csv', float_format='%.9f')
    print(all_scores.groupby(['part', 'idx'])[names].mean().groupby('part').mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    folder.mkdir(exist_ok=True, parents=True)
    weights = args.weights or folder
    event_dir = args.weights or events.folder
    old = [lgb.Booster(model_file=str(event_dir / f'{mode}.txt')) for mode in events.modes]
    base = fit_final()
    ranker = fit_rank21(holdout21())
    model = (*sequence.load(5, weights), old)
    frames = []
    for d in range(8, 13):
        batch, study, prior = guard.inputs(d, base)
        mask = np.ones(len(study[0]), bool)
        h = prepare(batch, d, base, 'full')
        z, z7, out = rank(h, d, prior, study, mask, ranker, model, inputs(d))
        f = source(d, ['search_id', 'item_id'])
        r = ranks(out, h['n'])
        f['score'] = 101 - r
        frames.append(f)
        sequence.data.cache_clear()
        print(d, len(f), ((r == 1) & (ranks(z7, h['n']) != 1)).sum(), flush=True)
        del h, batch, study, prior
    pd.concat(frames, ignore_index=True).to_csv(folder / 'choice.csv', index=False)
    if args.check:
        check(base, ranker, old, weights)


if __name__ == '__main__':
    main()

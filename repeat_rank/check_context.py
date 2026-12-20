import numpy as np
import pandas as pd
import lightgbm as lgb

import data20
from neighbours import inputs, baseline, train, folder
from events import modes, material, features, static
from context import rerank
from metric import sizes, evaluate
from thin15 import lookup


def buckets(d):
    f = pd.read_parquet(f'.cache/day_{d}.parquet', columns=['search_id', 'category', 'user_views_7d', 'pctr'])
    n = sizes(f.search_id)
    s = n.cumsum() - n
    hist = np.digitize(f.user_views_7d.fillna(-1).to_numpy()[s], [1, 10, 50])
    high = np.add.reduceat(f.pctr.to_numpy(), s) / n > 0.174
    length = np.digitize(n, [15, 40])
    cat = f.category.to_numpy()[s].astype(int)
    return ((cat * 4 + hist) * 3 + length) * 2 + high


def matched24(seed):
    rng = np.random.default_rng(seed)
    a = buckets(4)
    for d in range(8, 13):
        b = buckets(d)
        for rep in range(3):
            mask = np.zeros(len(a), bool)
            need = b
            for level in [1, 2, 6, 24]:
                extra = []
                for key in np.unique(need // level):
                    want = need[need // level == key]
                    available = np.flatnonzero((a // level == key) & ~mask)
                    count = min(len(want), len(available))
                    mask[rng.choice(available, count, replace=False)] = 1
                    extra.extend(want[count:])
                need = np.asarray(extra, dtype=int)
            assert mask.sum() == len(b)
            yield mask


def quotas24(seed):
    groups = buckets(4)
    seen = lookup(4)[2]
    rng = np.random.default_rng(seed + 187)
    target = np.diff(np.rint(np.cumsum([0, 5965, 6255, 5627, 6107, 5414]) * 10466 / 29368).astype(int))
    for j, m in enumerate(matched24(seed)):
        mask = m.copy()
        diff = target[j // 3] - seen[m].sum()
        pool = np.flatnonzero(m & (seen == (diff < 0)))
        avail = np.flatnonzero((~m) & (seen == (diff > 0)))
        remaining = abs(diff)
        for level in [1, 2, 6, 24, 100000]:
            if remaining == 0:
                break
            pool = pool[mask[pool]]
            avail = avail[~mask[avail]]
            idx = []
            for key in np.unique(groups[pool] // level):
                i = pool[groups[pool] // level == key]
                k = avail[groups[avail] // level == key]
                num = min(len(i), len(k))
                idx.extend(zip(rng.permutation(i)[:num], rng.permutation(k)[:num]))
            if idx:
                sel = rng.permutation(np.array(idx))[:remaining]
                mask[sel[:, 0]] = False
                mask[sel[:, 1]] = True
                remaining -= len(sel)
        assert mask.sum() == m.sum() and seen[mask].sum() == target[j // 3]
        yield mask


def sample(data, seed, cycles):
    return quotas24(seed)


def main():
    seed = 4673819
    base, models, signals, graphs, students = train()
    data20.build(4, data20.init(), [(seed, 3)], sampler=sample)
    batch = inputs(4, base, students)
    models6 = [lgb.Booster(model_file=str(folder / f'{mode}.txt')) for mode in modes]
    x = material(4)
    raw = static(4)
    active = x['active']
    rows = []
    for i, mask in enumerate(quotas24(seed)):
        h = baseline(4, base, models, signals, graphs, batch, mask, f'{seed}_{i}')
        dyn, names = features(x, mask)
        take = mask[active].repeat(x['n'][active])
        y = x['y'][(mask & active)[x['g']]]
        z = rerank(h, raw[take], dyn.astype('f2'), names, models6)
        v5 = evaluate(y, h['n'], -h['r'].astype(float))
        v6 = evaluate(y, h['n'], z)
        rows.append(
            dict(rep=1 + i % 3, day=8 + i // 3, total=mask.sum(), active=len(v6), v5=v5.mean(), v6=v6.mean())
        )
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table['delta'] = table.v6 - table.v5
    table.to_csv(folder / 'check.csv', index=False, float_format='%.9f')
    for rep, t in table.groupby('rep'):
        assert t.total.sum() == 29368 and t.active.sum() == 10466
        print(rep, np.average(t[['v5', 'v6']], weights=t.active, axis=0))
    print('ndcg', np.average(table[['v5', 'v6']], weights=table.active, axis=0))


if __name__ == '__main__':
    main()

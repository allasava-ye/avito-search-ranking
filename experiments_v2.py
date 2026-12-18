import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from blend_v2 import folder, inputs, network, trees, fallback, epochs, steps, seeds
from choice import models
from compare import normal, read
from experiments import call
from metric import evaluate


def train():
    raw = 'slim+text+group'
    call('refine.py', 'dev', raw, 'list', 'ce', 'event', 'rank_xendcg', 'lambdarank', 'multi')
    call('refine.py', 'dev', raw + '+exposure', 'ce', 'list', '--steps', *steps)
    call('refine.py', 'dev', raw + '+exposure+cross', 'ce', '--steps', *steps)
    call('trial.py')
    for extra in [[], ['cross']]:
        call('context_net.py', 'dev', '--extra', 'group', 'text', 'exposure', *extra,
             '--seeds', *seeds, '--steps', *epochs, '--kinds', 'list')
    call('context_net.py', 'dev', '--extra', 'group', 'text', 'exposure',
         '--steps', *epochs, '--kinds', 'ranknet', 'lambda', 'mle')
    for kinds, runs in [(['pair'], [42, 7, 11, 19, 123]), (['joint', 'pool'], [42, 11]), (['list'], [42])]:
        call('context_net.py', 'dev', '--seeds', *runs, '--kinds', *kinds)


def benchmark(day):
    end = day - 2
    data, n, base, repeat = inputs(end, day)
    y = data.target.to_numpy()
    results = {}

    def add(key, score):
        results[key] = evaluate(y, n, score).mean()

    add('v1', base)
    path = folder / f'pred/{end}_{day}'
    for file in sorted(path.glob('*.npz')):
        with np.load(file) as predictions:
            for step in predictions:
                add(file.stem + '_' + step, predictions[step])
    with np.load(folder / f'net/{end}_{day}.npz') as preds:
        for name in preds:
            add(name, preds[name])
    nets = {'net': network(end, day, n), 'net_cross': network(end, day, n, 'exposure_cross')}
    trees_by_type = {'ce': trees(end, day, n), 'list': trees(end, day, n, name='list'),
                     'cross': trees(end, day, n, 'exposure+cross')}
    raw = [read(end, day, tag, epoch) for tag, epoch, weight in models]
    logits = (np.log(raw[0]+1e-5) + np.log(raw[1]+1e-5) + raw[2]) / 3
    previous = {'base': base, 'repeat': base-repeat, 'log': normal(logits, n)-repeat}
    for net, tree, old, a, b in product(nets, trees_by_type, previous, [1, 2, 3], [1, 2]):
        name = f'{net}*{a} + {tree} + {old}*{b}'
        value = a*nets[net] + trees_by_type[tree] + b*previous[old]
        add(name, value)
        if name == 'net_cross*2 + ce + log*1':
            add('v2', np.where(data.category.isin(fallback), base, value / 4))
    return pd.Series(results, name=f'day_{day}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.run:
        train()
    table = pd.concat([benchmark(day) for day in [2, 3]], axis=1)
    table['avg'] = (5958 * table.day_2 + 5938 * table.day_3) / 11896
    table = table.sort_values('avg', ascending=False)
    print(table.head(10))
    Path('results').mkdir(exist_ok=True)
    table.to_csv('results/v2_experiments.csv', index_label='model', float_format='%.8f')

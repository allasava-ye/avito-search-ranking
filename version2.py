import argparse

import numpy as np

from blend_v2 import epochs, evaluate_days, folder, predict, seeds, steps
from choice import models
from experiments import call
from pipeline import fit_plan
from prepare import cache, default_archive, keys
from submit import read_scores, top10
from train import splits


def features(archive, cached):
    if not cached:
        call('prepare.py', '--archive', archive)
        for script in ['metric', 'words', 'features', 'idf', 'local', 'semantic']:
            call(script + '.py')
    for name, program in [('group', 'context_features'), ('text', 'lexical'),
                          ('exposure', 'exposure'), ('cross', 'rerank')]:
        if not cached or not all((folder / name / f'{d}.parquet').exists() for d in [*range(5), *range(8, 13)]):
            call(program + '.py', *(['--refresh'] if name == 'cross' and not cached else []))


def ready(end, day):
    path = cache / f'{end}_{day}'
    if not (path / 'rows.parquet').exists():
        return False
    for name, step, weight in models:
        tags = [name]
        if name.startswith('joint_contact'):
            tags = [name.replace('joint_contact', s) for s in ('event', 'contact')]
        for tag in tags:
            file = path / f'{tag}.npz'
            if not file.exists():
                return False
            with np.load(file) as predictions:
                if str(step) not in predictions:
                    return False
    return True


def train(stage, cached, kind='exposure'):
    if not cached or not all(ready(end, day) for end, day in splits[stage]):
        fit_plan(stage, models)
    call('refine.py', stage, 'slim+text+group+' + kind, 'ce', '--steps', *steps, '--refresh')
    call('context_net.py', stage, '--extra', 'group', 'text', kind, 'cross',
         '--seeds', *seeds, '--steps', *epochs, '--kinds', 'list')


def export(archive):
    frame, n, base, pred = predict(4, 8)
    scores = frame[keys].copy()
    scores['score'] = pred
    path = folder / 'predictions.csv'
    scores.to_csv(path, index=False)
    assert np.array_equal(top10(scores), top10(read_scores(path)))
    call('submit.py', '--archive', archive, '--predictions', path, '--output', 'result-v2')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=str, default=str(default_archive))
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--cached', action='store_true')
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    if not args.export:
        features(args.archive, args.cached)
        if args.check:
            train('dev', args.cached)
            train('hold', args.cached)
            call('exposure.py', '--thin')
            train('hold', args.cached, 'sparse')
        train('test', args.cached)
    if args.check:
        evaluate_days('results')
    export(args.archive)

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from compare import bootstrap, rows
from experiments import call
from final_rank.replacement import candidates, rerank
from metric import evaluate
from prepare import cache, default_archive, keys
from ranking import check_days
from ranking.blend import predict


def ready():
    files = ['step4/candidate', 'step5/new', 'step6/final', 'step7/v7', 'step8/v8', 'step9/v9']
    return all((cache / f'{name}_{day}.npy').is_file() for name in files for day in (*check_days, 8))


def train(archive, cached):
    if cached and ready():
        return
    import version3

    version3.train(archive, cached, True)
    paths = [Path.cwd()]
    for stage in ['foundation', 'selection', 'groups']:
        folder = Path.cwd() / 'final_rank' / stage
        paths.insert(1, folder)
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(map(str, paths)),
            PYTHONDONTWRITEBYTECODE='1',
            OPENBLAS_NUM_THREADS='1',
            MKL_NUM_THREADS='1',
            VECLIB_MAXIMUM_THREADS='1',
            OMP_NUM_THREADS='1',
        )
        subprocess.run([sys.executable, '-B', folder / 'build.py'], env=env, check=True)


def compare(cached):
    parts = []
    summary = []

    def record(day, v3, before, final, query):
        delta = final - v3
        last = final - before
        summary.append(
            [
                day,
                len(v3),
                v3.mean(),
                before.mean(),
                final.mean(),
                delta.mean(),
                *bootstrap(delta, query),
                last.mean(),
                *bootstrap(last, query),
            ]
        )

    for day in check_days:
        frame, n = rows(day - 2, day)
        sample = candidates(day)
        for key in keys:
            np.testing.assert_array_equal(frame[key].to_numpy(), sample[key].to_numpy())
        pos, rank = rerank(day, sample, cached)
        query = sample['query'].iloc[n.cumsum() - n].astype('string').fillna('').str.lower().str.replace('ё', 'е')
        query = query.str.split().str.join(' ').to_numpy()
        values = [evaluate(sample.target.to_numpy(), n, score) for score in (predict(day), -pos, -rank)]
        record(day, *values, query)
        parts.append((*values, query))
        rows.cache_clear()
    record('all', *(np.concatenate(v) for v in zip(*parts)))
    columns = 'day searches v3 before_last v4 delta_v3 low high delta_last last_low last_high'.split()
    table = pd.DataFrame(summary, columns=columns)
    Path('results').mkdir(exist_ok=True)
    table.to_csv('results/v4.csv', index=False, float_format='%.9f')
    print(table.to_string(index=False), flush=True)


def export(archive, output, cached):
    scores = candidates(8)
    _, rank = rerank(8, scores, cached)
    scores['score'] = -rank
    with TemporaryDirectory(dir=cache) as tmp:
        path = Path(tmp) / 'predictions.csv'
        scores.to_csv(path, index=False)
        call('submit.py', '--archive', archive, '--predictions', path, '--output', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, default=default_archive)
    parser.add_argument('--output', type=Path, default=Path('result-final'))
    parser.add_argument('--cached', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    train(args.archive, args.cached)
    if args.check:
        compare(args.cached)
    export(args.archive, args.output, args.cached)

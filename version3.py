import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import version2
from blend_v2 import epochs, seeds, steps
from compare import rows
from experiments import call
from prepare import cache, default_archive, keys
from ranking import check_days, days, folder, models, test_days
from ranking.blend import compare, predict
from train import splits


def complete(path, names):
    if not path.is_file():
        return False
    with np.load(path) as data:
        return set(names).issubset(data.files)


def ready(end, day):
    tree = cache / f'v2/pred/{end}_{day}/slim+text+group+exposure_ce_71.npz'
    net = cache / f'v2/net/{end}_{day}.npz'
    names = [f'list_group_text_exposure_cross_{s}_{e}' for s in seeds for e in epochs]
    return version2.ready(end, day) and complete(tree, map(str, steps)) and complete(net, names)


def train(archive, cached, check):
    if cached and not all((cache / f'x_{day}.parquet').exists() for day in days):
        raise SystemExit('для первого запуска убери --cached')
    version2.features(archive, cached)
    for stage in ('dev', 'hold', 'test'):
        if not cached or not all(ready(end, day) for end, day in splits[stage]):
            version2.train(stage, cached)

    modules = ['sequence', 'neighbors', 'value', 'history', 'affinity', 'variants', 'innovation']
    for name in modules:
        files = days
        if name == 'value':
            files = [*(f'train_{d}' for d in range(5)), *check_days, *test_days]
        if not cached or not all((folder / name / f'{d}.parquet').exists() for d in files):
            call('-m', 'ranking.' + name)
    call('-m', 'ranking.calibration')
    targets = [*check_days, 8] if check else [8]
    names = [f'{kind}{seed}' for kind, seed in models]
    missing = [d for d in targets if not cached or not complete(folder / f'networks/{d}.npz', names)]
    if missing:
        call('-m', 'ranking.network', *missing)


def export(archive, output):
    frame, _ = rows(4, 8)
    scores = frame[keys].copy()
    scores['score'] = predict(8)
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / 'predictions.csv'
        scores.to_csv(path, index=False)
        call('submit.py', '--archive', archive, '--predictions', path, '--output', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, default=default_archive)
    parser.add_argument('--output', type=Path, default=Path('result-step3'))
    parser.add_argument('--cached', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    train(args.archive, args.cached, args.check)
    if args.check:
        compare()
    export(args.archive, args.output)

import argparse
from pathlib import Path

from compare import mix, rows
from experiments import call, dev, full, train
from prepare import cache, default_archive, keys
from submit import top10, read_scores


def fit_plan(stage, models):
    jobs = {}
    for tag, step, _ in models:
        name, block, seed = tag.split('-')
        methods = name if not name.startswith('joint_') else 'event ' + name.removeprefix('joint_')
        jobs.setdefault((block, methods, seed), set()).add(step)
    for (block, methods, seed), steps in jobs.items():
        train(stage, block, methods, sorted(steps), int(seed))


def validate(models, ranks):
    from report import write

    fit_plan('hold', models)
    train('hold', full + '+past', 'ce', [65])
    train('hold', full, 'ce', [65])
    train('gap', full, 'ce', [65])
    write(models, ranks)


def export(archive, models, ranks):
    frame, _ = rows(4, 8)
    data = frame[keys].copy()
    data['score'] = mix(4, 8, models, ranks)
    path = cache / 'predictions.csv'
    data.to_csv(path, index=False)
    assert (top10(data) == top10(read_scores(path))).all()
    call('submit.py', '--archive', archive, '--predictions', path)


if __name__ == '__main__':
    from choice import models, ranks

    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, default=default_archive)
    parser.add_argument('--cached', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if not args.cached:
        call('prepare.py', '--archive', args.archive)
        for script in ['metric', 'words', 'features', 'idf', 'local', 'semantic']:
            call(script + '.py')
    if args.check:
        call('past.py')
        dev()
        call('blends.py')
        validate(models, ranks)
    fit_plan('test', models)
    export(args.archive, models, ranks)

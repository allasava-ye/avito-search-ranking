import argparse
import os
from pathlib import Path

from version5 import cache, default_archive, execute, models, root, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, default=default_archive)
    parser.add_argument('--output', type=Path, default=Path('result-refined'))
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--cached', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    archive = args.archive.expanduser().resolve()
    output = args.output.expanduser().resolve()
    weights = args.weights.expanduser().resolve() if args.weights else None
    os.chdir(root)
    if not args.cached:
        train(archive, False, False)
    flags = ['--check'] if args.check else []
    if weights:
        flags += ['--weights', weights]
    else:
        execute(models / 'events.py')
        days = [5, 4] if args.check else [5]
        execute(models / 'sequence.py', *days)
    execute(models / 'refine.py', *flags)
    scores = cache / 'sequence' / 'choice.csv'
    execute(root / 'submit.py', '--archive', archive, '--predictions', scores, '--output', output)


if __name__ == '__main__':
    main()

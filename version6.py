import argparse
import os
from pathlib import Path

from version5 import cache, default_archive, execute, models, root, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, default=default_archive)
    parser.add_argument('--output', type=Path, default=Path('result-context'))
    parser.add_argument('--cached', action='store_true', help='use the existing features from version 5')
    parser.add_argument('--reuse-models', action='store_true', help='reuse fitted models from version 6')
    parser.add_argument('--check', action='store_true', help='compare versions on day 4')
    args = parser.parse_args()
    archive = args.archive.expanduser().resolve()
    output = args.output.expanduser().resolve()
    os.chdir(root)
    if not args.reuse_models:
        if not args.cached:
            train(archive, False, False)
        execute(models / 'neighbours.py')
        execute(models / 'events.py')
    if args.check:
        execute(models / 'check_context.py')
    execute(models / 'context.py')
    scores = cache / 'sixth_step' / 'choice.csv'
    execute(root / 'submit.py', '--archive', archive, '--predictions', scores, '--output', output)


if __name__ == '__main__':
    main()

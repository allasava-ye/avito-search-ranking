import argparse
import os
from pathlib import Path

from version5 import cache, default_archive, execute, models, root, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, default=default_archive)
    parser.add_argument('--output', type=Path, default=Path('result-guard'))
    parser.add_argument('--cached', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    archive = args.archive.expanduser().resolve()
    output = args.output.expanduser().resolve()
    os.chdir(root)
    if not args.cached:
        train(archive, False, False)
    flags = ['--check'] if args.check else []
    execute(models / 'guard.py', *flags)
    scores = cache / 'seventh_step' / 'choice.csv'
    execute(root / 'submit.py', '--archive', archive, '--predictions', scores, '--output', output)


if __name__ == '__main__':
    main()

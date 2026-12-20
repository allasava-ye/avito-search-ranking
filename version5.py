import argparse
import os
import subprocess
import sys
from pathlib import Path

from prepare import cache, default_archive


root = Path(__file__).resolve().parent
models = root / 'repeat_rank'
folder = cache / 'twentyfirst'


def execute(script, *args):
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(map(str, [script.parent, root]))
    env['ARROW_NUM_THREADS'] = '2'
    subprocess.run([sys.executable, '-B', 'run.py', script, *map(str, args)], check=True, env=env)


def train(archive, cached, check):
    flags = ['--cached'] if cached else []
    execute(models / 'prior/build.py', '--archive', archive, *flags)
    days = [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]
    targets = [2, 3, 4, 8]
    if not cached:
        execute(models / 'market15.py', *days)
        execute(models / 'trees15.py', ','.join(map(str, targets)), 'click')
        execute(models / 'fresh_lex.py', 'prep', *days)
        execute(models / 'fresh_lex.py', 'fit', *targets)
        execute(models / 'behaviour.py', *targets)
        execute(models / 'token15.py', 'prep', *days)
        execute(models / 'token15.py', 'train', *targets)
        execute(models / 'semantic16.py', *targets)
        execute(models / 'personal16.py', *targets)
        execute(models / 'cross17.py')
        execute(models / 'base17.py', 3, 4, 8)
        execute(models / 'base19.py')
    flags = ['--check'] if check else []
    if not cached or check:
        execute(models / 'data20.py', *flags, *(['--cached'] if cached else []))
    execute(models / 'rank21.py', *flags)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, default=default_archive)
    parser.add_argument('--output', type=Path, default=Path('result-repeat'))
    parser.add_argument('--cached', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    archive = args.archive.expanduser().resolve()
    output = args.output.expanduser().resolve()
    os.chdir(root)
    train(archive, args.cached, args.check)
    execute(root / 'submit.py', '--archive', archive, '--predictions', folder / 'choice.csv', '--output', output)


if __name__ == '__main__':
    main()

import subprocess
import sys


full = 'full+idf+semantic+local'
slim = 'slim+idf+semantic+local'


def call(script, *args):
    subprocess.run([sys.executable, 'run.py', script, *map(str, args)], check=True)


def train(stage, block, methods, steps, seed=42):
    call('train.py', stage, block, '--methods', *methods.split(), '--steps', *steps, '--seed', seed)


def dev():
    for block in ['raw', 'context', 'full']:
        train('dev', block, 'rank reg', [25, 50, 80, 120, 180])
    train('dev', 'full+idf', 'reg weighted ce event contact conditional gain', [25, 50, 80])
    train('dev', slim, 'catreg cat xgb softmax', [20, 40, 65])
    for block in ['full+idf+semantic', full, full + '+counts', slim]:
        train('dev', block, 'ce', [40, 65, 90, 125])
    train('dev', slim, 'net', [2, 4, 6, 9, 12])
    train('dev', slim, 'ce_small ce_deep', [40, 65, 90])
    train('dev', full, 'ce', [65, 90], 71)
    call('ablation.py')
    train('dev', 'raw', 'event rank10 rank20', [25, 50])
    train('dev', 'raw', 'all', [25, 50])
    train('dev', slim, 'net', [4, 6, 8], 71)
    call('compare.py')


if __name__ == '__main__':
    dev()

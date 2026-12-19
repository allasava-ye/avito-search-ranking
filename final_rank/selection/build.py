import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

from prepare import cache
from ranking import check_days, days

root = cache / 'step6'
folds = (*check_days, 8)
stages = (0, 1, *folds)


def run(script, *args):
    print(script, *args, flush=True)
    path = Path(__file__).with_name(script + '.py')
    subprocess.run([sys.executable, '-B', path, *map(str, args)], check=True)


def missing(pattern, group):
    return [d for d in group if not (root / pattern.format(d)).is_file()]


def build():
    os.environ.update(
        OMP_NUM_THREADS='1',
        VECLIB_MAXIMUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
        PYTHONHASHSEED='0',
    )
    if sys.platform == 'darwin':
        libs = Path(find_spec('sklearn').origin).parent / '.dylibs'
        old = os.environ.get('DYLD_FALLBACK_LIBRARY_PATH', '/usr/local/lib:/usr/lib')
        os.environ['DYLD_FALLBACK_LIBRARY_PATH'] = f'{libs}:{old}'

    for script, pattern, group in [
        ('teachers', 'proxy_{}.npy', (0, 1)),
        ('features6', 'features_{}.parquet', days),
        ('encode', 'text_{}.npz', days),
        ('peers6', 'peers_{}.parquet', days),
        ('specs6', 'tags_{}.parquet', days),
        ('graph6', 'semantic_{}.npy', folds),
    ]:
        pending = missing(pattern, group)
        if pending:
            run(script, *pending)
    if missing('paths/trace_{}.parquet', days):
        run('trace6', *stages)
    for script, name in [('trace_model', 'tracer'), ('wordvote', 'copy'), ('lexicon6', 'language')]:
        if missing(name + '_{}.npz', folds):
            run(script, *stages)
    run('choose')


if __name__ == '__main__':
    build()

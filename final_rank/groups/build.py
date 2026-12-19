import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare import cache
from ranking import check_days


def build(folds=(*check_days, 8)):
    env = dict(
        os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1'
    )
    if sys.platform == 'darwin':
        libs = Path(find_spec('sklearn').origin).parent / '.dylibs'
        old = env.get('DYLD_FALLBACK_LIBRARY_PATH', '/usr/local/lib:/usr/lib')
        env['DYLD_FALLBACK_LIBRARY_PATH'] = f'{libs}:{old}'

    for stage in [7, 8, 9]:
        (cache / f'step{stage}').mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=cache / 'step7') as temp:
        env['AVITO_GROUP_WORK'] = temp
        for script in ['groupfit', 'groupboost', 'outside', 'shortlist', 'within', 'contrast9', 'decide']:
            path = Path(__file__).with_name(script + '.py')
            print(script, *folds, flush=True)
            subprocess.run([sys.executable, '-B', path, *map(str, folds)], check=True, env=env)


if __name__ == '__main__':
    build()

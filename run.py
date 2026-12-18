import os
import sys
from importlib.util import find_spec
from pathlib import Path


if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    os.environ.update(PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
                      OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      VECLIB_MAXIMUM_THREADS='1', OMP_NUM_THREADS='4', OMP_WAIT_POLICY='PASSIVE')
    if sys.platform == 'darwin':
        libs = Path(find_spec('sklearn').origin).parent / '.dylibs'
        old = os.environ.get('DYLD_FALLBACK_LIBRARY_PATH', '/usr/local/lib:/usr/lib')
        os.environ['DYLD_FALLBACK_LIBRARY_PATH'] = f'{libs}:{old}'
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])

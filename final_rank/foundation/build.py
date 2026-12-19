import os
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pyarrow as pa

from candidate import scoring, spread
from common import cache, rank, standard
from compare import rows
from data import single
from prepare import keys
from ranking import check_days, test_days


def replace(base, n, votes, bias):
    pos = rank(base, n)
    g = np.repeat(np.arange(len(n)), n)
    start = n.cumsum() - n
    ten = np.lexsort((pos, g))[start + np.minimum(n - 1, 9)]
    z = standard(base, n)

    def winner(values, margin):
        tail = np.where(pos > 20, values, -np.inf)
        best = np.maximum.reduceat(tail, start)
        idx = np.minimum.reduceat(np.where(tail == best[g], np.arange(len(g)), len(g)), start)
        return idx, (n > 20) & (values[idx] - values[ten] > margin)

    candidate, voted = winner(votes + .25 * z, -.2)
    similar, supported = winner(z + standard(bias, n).clip(-3, 3), 2.)
    take = voted | supported
    new = np.where(supported, similar, candidate)[take]
    old = ten[take]
    result = base.copy()
    result[new], result[old] = base[old], base[new]
    return result


def build():
    import preference
    from specialist import augment, examples, train

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    for folder in ('step4', 'step5'):
        (cache / folder).mkdir(exist_ok=True)
    median = spread()
    context = preference.fit()
    samples = []
    for day in (*check_days, 8):
        if day in (2, 3):
            samples.append(examples(day - 2))
            models = train(samples)
            if day == 3:
                samples.clear()
        frame, n, _, base = scoring(day, median)
        np.save(cache / f'step4/candidate_{day}.npy', base)
        votes, bias = [], []
        offset = 0
        for d in ([day] if day < 5 else test_days):
            f, lengths, x = single(d)
            part = slice(offset, offset + len(f))
            assert frame.iloc[part][keys].reset_index(drop=True).equals(f[keys])
            x = augment(x, lengths, base[part])
            votes.append(np.mean([m.predict(x, raw_score=True, num_threads=1) for m in models], axis=0))
            del x
            bias.append(preference.signal(d, context))
            offset += len(f)
        assert offset == len(base)
        scores = replace(base, n, np.concatenate(votes), np.concatenate(bias))
        np.save(cache / f'step5/new_{day}.npy', scores)
        print(day, len(n), np.count_nonzero(base != scores) // 2, flush=True)
        rows.cache_clear()


if __name__ == '__main__':
    if sys.platform == 'darwin':
        libs = str(Path(find_spec('sklearn').origin).parent / '.dylibs')
        old = os.environ.get('DYLD_FALLBACK_LIBRARY_PATH', '/usr/local/lib:/usr/lib')
        if libs not in old.split(':'):
            os.environ['DYLD_FALLBACK_LIBRARY_PATH'] = f'{libs}:{old}'
            os.execv(sys.executable, [sys.executable, '-B', *sys.argv])
    build()

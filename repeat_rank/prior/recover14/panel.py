import numpy as np

import stage9
import stage11
import stage13
from experiments import call
from finish.selection import forecast
from pick.selection import order
from prepare import cache

folder = cache / 'fourteenth'


def collect(day, frame, cached):
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / f'panel_{day}.npy'
    base = folder / f'base_{day}.npy'
    if cached and file.exists():
        panel = np.load(file)
        if len(panel) == len(frame) and base.exists() and np.array_equal(panel[:, -1], np.load(base)):
            return panel
    twelve, *_, current = stage13.order(day, frame, cached)
    four, _, five = forecast(day, frame, 5, True)
    six = order(day, frame, 5, True)[-1]
    seven, eight, _, _, nine = stage9.order(day, frame, True)
    ten, *_, eleven = stage11.order(day, frame, True)
    panel = np.column_stack((four, five, six, seven, eight, nine, ten, eleven, twelve, current))
    np.save(file, panel.astype('int16'))
    if not base.exists() or not np.array_equal(current, np.load(base)):
        np.save(base, current)
        path = folder / f'net_0_6_{day}.npy'
        if path.exists() and cached:
            call('-m', 'recover14.network', 0, 6, day)
    return panel


def scores(day, cached):
    file = folder / f'net_0_6_{day}.npy'
    if not cached or not file.exists():
        call('-m', 'recover14.network', 0, 6, day)
    return np.load(file).astype('f')

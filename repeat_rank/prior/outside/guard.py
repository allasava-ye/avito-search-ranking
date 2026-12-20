import numpy as np

from final_rank.foundation.common import standard
from outside.attributes import channels, folder, select


def cautious(day, n, position, eligible, protected, scale=1., shift=0., margin=.5):
    core = select(day, n, position, eligible, protected, False, scale, shift)
    broad = select(day, n, position, eligible, protected, True, scale, shift)
    signal = np.load(folder / f'attributes_{day}.npy', mmap_mode='r')
    residual = standard(signal[:, channels.index('signal')], n).clip(-4, 4)
    incoming = (core != broad) & (broad <= 10)
    outgoing = (core != broad) & (broad > 10)
    diff = np.add.reduceat(residual * (outgoing.astype(float) - incoming), n.cumsum() - n)
    return np.where(np.repeat(diff > margin, n), broad, core)

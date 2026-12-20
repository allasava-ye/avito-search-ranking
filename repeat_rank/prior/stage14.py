import numpy as np
from metric import sizes
from recover14 import panel
from recover14.selection import Pool


def order(day, frame, cached):
    n = sizes(frame.search_id)
    versions = panel.collect(day, frame, cached)
    net = panel.scores(day, cached)
    pool = Pool(day, n, versions, net)
    stages = pool.choose()
    for pos in stages:
        assert np.all(pos[pool.p <= 5] == pool.p[pool.p <= 5])
        assert (np.add.reduceat(pos != pool.p, pool.s) <= 2).all()
    return pool, net, versions, stages

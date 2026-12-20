import numpy as np

from recovery.pool import propose


def masks(day, n, seven, eight, nine):
    first = np.zeros(len(nine), bool)
    for take, _, eligible, *_ in propose(day, n, seven):
        first[take[eligible]] = True
    protected = (seven != eight) | (eight != nine)
    eligible = (nine > 20) & ~first & ~protected
    return eligible, protected, first

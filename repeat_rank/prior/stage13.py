import stage11
import stage12
from experiments import call
from metric import sizes
from joint import choose
from ranking import check_days


def train(archive, cached, check):
    stage11.train(archive, cached, check)
    days = (*check_days, 8) if check else [8]
    missing = [d for d in days if not cached or any(
        not (choose.folder / f'joint_{k}_{d}.npy').is_file() for k in range(6)
    )]
    if missing:
        call('-m', 'joint.model', 0, 6, *missing)


def order(day, frame, cached):
    n = sizes(frame.search_id)
    base = stage12.order(day, frame, cached)[-1]
    data = choose.prepare(day, n, base)
    forecasts = choose.scores(day, n, data[0])
    predictions = choose.apply(n, base, data, forecasts)
    return (base, *predictions)

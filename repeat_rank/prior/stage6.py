import stage5
from experiments import call
from pick import prices, typical
from pick.selection import folder
from ranking import check_days, test_days


def train(archive, cached, check):
    stage5.train(archive, cached, check)
    days = (*check_days, *test_days) if check else test_days
    if not cached or not all((prices.folder / f'{d}.npy').exists() for d in days):
        call('-m', 'pick.prices')
    needed = [d for d in days if not cached or not (typical.folder / f'market_{d}.npy').exists()]
    if needed:
        call('-m', 'pick.typical', *needed)
    folds = (*check_days, 8) if check else [8]
    missing = [d for d in folds if not cached or not (folder / f'nets/view_3_{d}.npy').exists()]
    if missing:
        call('-m', 'pick.attention', 3, *missing)

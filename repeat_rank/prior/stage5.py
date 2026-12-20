from finish.selection import folder
import version4
from experiments import call
from ranking import check_days


count = 5


def train(archive, cached, check):
    version4.train(archive, cached)
    days = (*check_days, 8) if check else [8]
    if not cached or not all((folder / f'regime/old_{d}.npy').exists() for d in days):
        call('-m', 'finish.scale')
    pending = [d for d in days if not cached or not (folder / f'neural/avg_{count}_{d}.npy').exists()]
    if pending:
        call('-m', 'finish.choice', count, *pending)

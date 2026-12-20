import stage7
from experiments import call
from learner import scout
from recourse import analogues
from ranking import check_days


def train(archive, cached, check):
    stage7.train(archive, cached, check)
    days = (*check_days, 8) if check else [8]
    missing = [d for d in days if not cached or not (scout.folder / f'scout_3_{d}.npy').is_file()]
    if missing:
        call('-m', 'learner.model', 3, *missing)
    missing = [d for d in days if not cached or not (analogues.folder / f'{d}.npy').is_file()]
    if missing:
        call('-m', 'recourse.analogues', *missing)

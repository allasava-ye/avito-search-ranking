import stage6
from experiments import call
from retriever.promote import folder
from ranking import check_days


def train(archive, cached, check):
    stage6.train(archive, cached, check)
    days = (*check_days, 8) if check else [8]
    missing = [d for d in days if not cached or not (folder / f'recall_6_{d}.npy').is_file()]
    if missing:
        call('-m', 'retriever.network', *missing)

import argparse
from pathlib import Path

import numpy as np

import stage13
import stage14
from final_rank.replacement import candidates
from prepare import cache


def build(archive, cached):
    folder = cache / 'twentyfirst'
    folder.mkdir(parents=True, exist_ok=True)
    days = [3, 4, 8]
    if not cached or not all((cache / f'fourteenth/panel_{d}.npy').exists() for d in days):
        stage13.train(archive, cached, True)
    for day in days:
        frame = candidates(day)
        _, _, versions, stages = stage14.order(day, frame, cached)
        for key, rank in [('old', versions[:, 0]), ('prior', stages[1])]:
            assert len(rank) == len(frame) and rank.min() == 1 and rank.max() <= 100
            np.save(folder / f'{key}{day}.npy', rank.astype('uint8'))
        print('день', day, 'объявлений', len(frame), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--cached', action='store_true')
    args = parser.parse_args()
    build(args.archive, args.cached)

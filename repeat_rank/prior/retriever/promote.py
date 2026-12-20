import numpy as np
import pandas as pd

from final_rank.foundation.common import rank, standard
from pick.selection import exchange
from prepare import cache
from ranking import test_days

folder = cache / 'seventh/retriever'


def promote(day, n, position):
    days = [day] if day < 5 else test_days
    columns = ['category', 'prob_mean', 'prob_std', 'pctr', 'user_item_views_7d']
    rows = pd.concat(
        [pd.read_parquet(cache / f'step6/features_{d}.parquet', columns=columns) for d in days],
        ignore_index=True,
    )
    starts = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    context = rows.iloc[starts]
    high = context.prob_mean.to_numpy() > .15
    seen = np.maximum.reduceat(rows.user_item_views_7d.fillna(0).to_numpy(), starts) > 0
    use = (context.category.to_numpy() != 10) & (high | (context.prob_std.to_numpy() >= .03) | seen)
    raw = np.load(folder / f'recall_6_{day}.npy')[:, 0]
    ctr = standard(rows.pctr, n).clip(-4, 4)
    adjusted = standard(raw, n).clip(-4, 4) - np.where(high, .45, .30)[group] * ctr
    score = standard(adjusted, n).clip(-4, 4)
    priority = rank(score, n)
    take = np.lexsort((position, -score, position <= 10, group))[starts]
    inside = (position >= 6) & (position <= 10)
    drop = np.lexsort((position, score, ~inside, group))[starts]
    use &= (n > 10) & (priority[take] <= 5) & (priority[drop] > np.where(high, 25, 17))
    return exchange(position, take, drop, use)

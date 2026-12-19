import re
from collections import Counter, deque

import numpy as np
import pandas as pd
import pyarrow as pa

from lexical import fold, stop
from metric import sizes
from prepare import cache
from ranking import days
from words import part


folder = cache / 'ranking/history'
profile = ('location_id category user_views_7d user_logcat_views_7d '
           'user_logcat_median_view_price_7d').split()
fields = profile + ('search_id item_id query title price user_item_views_7d '
                    'user_item_hours_since_view user_logcat_hours_since_view').split()
names = ('available steps distinct searched missing numeric history prior strength same '
         'latest recurring cost low high latest_cost together seen seen_age overlap promoted').split()
word = re.compile('[а-яa-z0-9]+')


def tokens(text):
    return {t for t in word.findall(text.lower().replace('ё', 'е')) if len(t) > 1}


def normalized(text):
    parts = part.findall(text.lower().replace('ё', 'е'))
    return {fold(t) for t in parts if len(t) > 1 and t not in stop}


def links(frame, start, group):
    views = frame.user_logcat_views_7d.fillna(0).to_numpy()
    best = views == np.maximum.reduceat(views, start)[group]
    rows = np.minimum.reduceat(np.where(best, np.arange(len(frame)), len(frame)), start)
    anchors = frame.iloc[rows]
    key = anchors.groupby(profile, sort=False).ngroup().fillna(-1).to_numpy()
    time = np.rint(anchors.user_logcat_hours_since_view.fillna(-1).to_numpy() * 3600).astype(int)
    unique = ~pd.DataFrame({'key': key, 'time': time}).duplicated(keep=False).to_numpy()
    valid = (time > 0) & (key >= 0) & unique
    order = np.lexsort((time, key))
    order = order[valid[order]]
    depth = 0
    for j, i in zip(order, order[1:]):
        pause = time[i] - time[j]
        if key[j] == key[i] and pause <= 1800:
            depth += 1
            yield j, i, depth, pause
        else:
            depth = 0


def rel(x, n):
    x = np.array(x, dtype='float64', copy=True)
    np.nan_to_num(x, copy=False)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    diff = x - (np.add.reduceat(x, start) / n)[group]
    std = np.sqrt(np.add.reduceat(diff ** 2, start) / n)
    return (diff / std[group].clip(min=1e-6)).clip(-2.5, 2.5)


def adjustment(values, n):
    cost, text, price, old, novelty, changed = values
    seen = -.23 * rel(cost, n) + .12 * rel(text, n) + .05 * rel(price, n)
    intent = (.13 * rel(old, n) - .11 * rel(novelty, n)) * changed
    return 1.5 * (seen + intent)


def build(day):
    frame = pd.read_parquet(cache / f'day_{day}.parquet', columns=fields)
    n = sizes(frame.search_id)
    start = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    query = frame['query'].fillna('').to_numpy()[start]
    titles = frame.title.fillna('').to_numpy()
    cost = np.log1p(frame.price.to_numpy())
    views = frame.user_item_views_7d.fillna(0).to_numpy()
    hours = frame.user_item_hours_since_view.fillna(1e4).to_numpy()
    items = pd.factorize(frame.item_id)[0]
    out = np.zeros((len(frame), len(names)), dtype='float32')
    signals = np.zeros((6, len(frame)), dtype='float32')

    for j, i, depth, pause in links(frame, start, group):
        if depth == 1:
            terms, used, watched = Counter(), Counter(), {}
            recent, vocabulary, elapsed = deque(maxlen=25), set(), 0
        previous = tokens(query[j])
        terms.update(normalized(query[j]))
        for r in range(start[j], start[j] + n[j]):
            used[items[r]] += 1
            raw = tokens(titles[r])
            vocabulary.update(raw)
            if views[r] > 0:
                recent.append((cost[r], raw))
                stamp = hours[r] * 3600 - elapsed
                watched[items[r]] = cost[r], normalized(titles[r]), stamp, views[r]
        elapsed += pause
        current = normalized(query[i])
        missing = terms.keys() - current
        count = max(1, sum(terms.values()))
        seen = set().union(*(v[1] for v in recent))
        prior = sorted(watched.values(), key=lambda v: v[2])[:18]
        union = set().union(*(v[1] for v in prior))
        prices = np.array([v[0] for v in prior])
        weights = np.array([np.log1p(v[3]) / (1 + (elapsed + v[2]) / 86400) for v in prior])
        if prior:
            weights /= weights.sum()

        old = slice(start[j], start[j] + n[j])
        page = slice(start[i], start[i] + n[i])
        viewed = (views[old] > 0).astype('float32')
        if viewed.any():
            viewed /= viewed.sum()
            density = np.exp(-2 * np.abs(cost[page, None] - cost[old]))
            signals[2, page] = (density * viewed).sum(axis=1)
        signals[5, page] = query[i] != query[j]
        for k in range(page.start, page.stop):
            raw = tokens(titles[k])
            signals[0, k] = min((abs(cost[k] - p) for p, _ in recent), default=-1)
            signals[1, k] = len(raw & seen) / max(1, len(raw))
            signals[3, k] = len(raw & previous) / max(1, len(previous))
            signals[4, k] = len(raw - vocabulary) / max(1, len(raw))
            title = normalized(titles[k])
            extra = title - current
            important = title & missing
            out[k, :7] = (1, depth, len(prior), sum(terms[t] for t in title) / count,
                          len(important) / max(1, len(missing)), sum(t.isdigit() for t in important),
                          len(extra & union) / max(1, len(extra)))
            out[k, 17:19] = used[items[k]], np.log1p(elapsed)
            if prior:
                gap = cost[k] - prices
                sim = np.exp(-2 * np.abs(gap))
                txt = np.array([len(title & t) / max(1, len(title | t)) for _, t, *_ in prior])
                attr = np.array([len(extra & t) / max(1, len(extra | (t - current))) for _, t, *_ in prior])
                out[k, 7:17] = (txt @ weights, attr @ weights, items[k] in watched, txt[0], attr.max(),
                                sim @ weights, gap.min(), gap.max(), sim[0], ((txt + attr) * sim).max())
                out[k, 19:] = (txt * sim).max(), (txt * (gap < 0)).max()

    result = pd.DataFrame(out, columns=names).add_prefix('path_')
    result['history_delta'] = adjustment(signals, n)
    assert result.index.equals(frame.index) and np.isfinite(result.to_numpy()).all()
    return result


if __name__ == '__main__':
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    folder.mkdir(exist_ok=True, parents=True)
    for day in days:
        result = build(day)
        result.to_parquet(folder / f'{day}.parquet', index=False, compression='zstd')
        print(day, len(result), int(result.path_available.sum()))

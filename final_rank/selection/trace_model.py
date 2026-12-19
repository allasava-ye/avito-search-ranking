import gc
import sys

from base6 import Batch, active, dayparts, expected, history, np, pd, root, sizes, standard
from trace6 import passages


def design(d, n):
    a = pd.read_parquet(passages / f'trace_{d}.parquet')
    fields = 'past_relative prob_z cost_z fresh_z cross_std nb_peer_p user_item_views_7d exp_local_count'
    b = pd.read_parquet(root / f'features_{d}.parquet', columns=fields.split()).fillna(0.0)

    def z(v):
        return standard(v, n).clip(-2.5, 2.5)

    y = pd.DataFrame({key: z(v) for key, v in a.items() if key not in ('linked', 'depth', 'same', 'pause')}, dtype='f')
    y['shift_lex'] = z(a.win_title - a.mean_affinity)
    y['deeper'] = z(a.centered_p) * z(b.nb_peer_p)
    y['same_but'] = z(a.previous_p - a.repeats * b.prob_z)
    y['benefit'] = z(a.repeats * (b.past_relative + b.prob_z))
    y['seen_before'] = z(a.repeats * (b.user_item_views_7d > 0))
    y['contrast'] = z(a.hidden) * z(b.prob_z)
    y['cost_p'] = z(a.win_price) * z(b.cost_z)
    y['latent_terms'] = z(a.win_joint) * z(b.cross_std)
    y['fresh_intent'] = z(a.win_joint) * z(b.fresh_z)
    y['budget_p'] = z(a.win_budget) * z(b.past_relative)
    y['price_direction'] = z(a.price_jump) * np.nan_to_num((a.price_jump - b.cost_z).to_numpy()).clip(-1, 1)
    y['novel'] = z(a.mean_affinity) * z(b.exp_local_count)
    y['agreement'] = z(a.centered_p) - z(a.expected_p)
    y['anchor'] = z(a.win_joint) - z(a.mean_affinity)
    y['old_age'] = z(a.win_price) * z(b.fresh_z)
    y['complement'] = z(a.win_title) * z(b.cost_z)
    y['counter'] = z(a.top_seen) * z(b.prob_z)
    y = y.astype('f')
    links = a.linked.to_numpy() > 0
    repeat = np.repeat(np.maximum.reduceat(a.repeats.to_numpy(), n.cumsum() - n), n)
    conditions = {'short': a.pause < 20, 'same_query': a.same > 0, 'overlap': repeat > 0, 'long': a.depth > 2}
    block = [y]
    for k, v in conditions.items():
        subset = y.iloc[:, :33]
        block.append(subset.mul(np.array(v, dtype='f'), axis=0).add_prefix(k + '_'))
    tight = pd.concat(block, axis=1).astype('f')
    assert np.isfinite(tight.to_numpy()).all()
    return links, tight


def prepare(d):
    batch = Batch(d)
    m, x = design(d, batch.n)
    err, p, w = expected(batch)
    a = x.to_numpy(dtype='f')
    h = np.add.reduceat(a * p[:, None].astype('f'), batch.s, axis=0)
    a = (a - h[batch.g])[m]
    gram = a.T @ (a * w[m, None].astype('f'))
    gradient = err[m].astype('f') @ a
    np.savez(passages / f'train_{d}.npz', gram=gram, g=gradient)


def score(d):
    tables = [np.load(passages / f'train_{k}.npz') for k in history(d)]
    gram, grad = [sum(t[k] for t in tables) for k in ['gram', 'g']]
    weights = np.linalg.solve(gram + np.eye(len(grad)) * 1000.0, grad).astype('f')
    batch = Batch(d)
    matrix = np.empty((len(batch.g), len(weights)), dtype='f', order='F')
    mask = np.empty(len(batch.g), dtype=bool)
    start = 0
    for day in dayparts(d):
        linked, features = design(day, sizes(active(day).search_id))
        end = start + len(linked)
        matrix[start:end] = features.to_numpy()
        mask[start:end] = linked
        start = end
        del features
    assert start == len(batch.g)
    values = (batch.z + 2.0 * (matrix @ weights) * mask).astype('f')
    np.savez(root / f'tracer_{d}.npz', broad=values)


if __name__ == '__main__':
    for day in map(int, sys.argv[1:]):
        if day < 5:
            prepare(day)
        if day >= 2:
            score(day)
        gc.collect()

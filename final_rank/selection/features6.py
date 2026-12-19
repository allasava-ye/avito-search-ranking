import gc
import sys

from base6 import active, np, pd, root, standard
from candidate import synchronized
from data import single


def ext(x, n, age, p):
    g = np.repeat(np.arange(len(n)), n)
    start = n.cumsum() - n

    def avg(v):
        return np.add.reduceat(v, start)[g] / n[g]

    def normalize(v):
        return standard(v, n).clip(-3, 3)

    def logit(v):
        return np.log(v.clip(0.001, 1) / np.clip(1 - v, 0.001, 1))

    v = normalize(p)
    u = normalize(np.log1p(x.price.to_numpy()))
    a = normalize(np.log1p(age))
    med = x.price_vs_user_logcat_median_7d
    prior = normalize(-med.abs().fillna(2).to_numpy())
    cross = normalize(x.cross)
    lex = normalize(x.txt_tri)
    e5 = normalize(x.sem_cos)
    newest = age == np.minimum.reduceat(age, start)[g]
    same = synchronized(age, n)
    extras = dict(
        vol_price=u * avg(u * v),
        vol_age=a * avg(a * v),
        vol_history=prior * avg(prior * v),
        vol_vocab=lex * avg(lex * v),
        vol_embedding=e5 * avg(v * e5),
        vol_exact=cross * avg(v * cross),
        time_new=newest,
        time_low=newest & (p < avg(p)),
        time_repeat=same,
        price_logit=normalize(logit(p)),
        cos_lex=cross - lex,
        text_excess=cross - v,
        match_price=normalize((x.txt_tri * x.w_precision).to_numpy()),
        past_relative=prior,
        seen_candidate=x.user_item_views_7d.gt(0),
        interest=normalize(x.user_item_views_7d.fillna(0)),
        repeat_rel=normalize(np.log1p(x.exp_local_count)),
        competition=normalize(x.nb_peer_p),
        cost_integer=x.price.mod(100).eq(0),
        cost_tail=x.price.mod(1000),
        pctr_zero=(p == 0),
        similar_price=(np.abs(med) < 0.1),
        same_name=normalize(x.txt_count),
        excess=p - avg(p),
        above=normalize(x.g_fresher),
        log_words=normalize(np.log1p(x.txt_twords)),
    )
    return pd.DataFrame(extras, dtype='f')


def make(d):
    fn = root / f'features_{d}.parquet'
    if fn.exists():
        return
    f, n, x = single(d)
    row = active(d, 'item_age_days pctr')
    assert np.array_equal(row.item_id.to_numpy(), f.item_id.to_numpy())
    x = pd.concat([x, ext(x, n, row.item_age_days.to_numpy(), row.pctr.to_numpy())], axis=1)
    assert x.columns.is_unique
    x.to_parquet(fn, index=False, compression='zstd')
    print(d, x.shape, flush=True)


if __name__ == '__main__':
    for k in sys.argv[1:]:
        make(int(k))
        gc.collect()

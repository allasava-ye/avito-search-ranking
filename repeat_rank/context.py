import numpy as np
import pandas as pd
import lightgbm as lgb

from events import modes, material, features, shifts, static
from market15 import source
from neighbours import folder, ranks

calibration = {
    'shift': 0.13241324,
    'both': 0.064561784,
    'history': -0.0187705,
    'old': -0.13013147,
    'origin': -0.011695904,
    'prior': -0.0168669,
    'slope': -0.08307612,
    'prior_hi': -0.0012738162,
    'echo': 0.23379092,
    'contact': -0.12585543,
    'click': -0.002930879,
    'first': -0.0036816574,
    'repeat': 0.0007507573,
    'post': -0.013294838,
    'high': -0.099088654,
    'delayed': -0.08199205,
    'rising': -0.08742965,
    'falling': 0.030228263,
    'other': 0.014716193,
    'near': -0.011108056,
    'signal': -0.10077545,
    'reveal': 0.0079408875,
    'growth': 0.10913131,
    'same': -0.009338439,
    'timed': -0.034526978,
    'trust': -0.008198309,
    'precise': -0.06598019,
    'constant': -0.06345328,
    'visited': -0.0068921223,
    'seen': -0.021031532,
    'multiple': -0.013464326,
    'previous': 0.0033168874,
    'divergent': -0.017380288,
    'earlier': -0.029049737,
    'matched': 0.0019671216,
    'cert': 0.01642566,
    'confidence': 0.032398224,
    'overlap': 0.0012469467,
    'clock': 0.008838003,
    'next': 0.05902763,
    'last': -0.0705359,
    'nextchoice': 0.0033537794,
    'prevchoice': 0.027863795,
    'nextprice': 0.09010952,
    'prevprice': -0.03771563,
}


def rerank(h, x, dyn, names, models):
    g, n, s = h['g'], h['n'], h['s']
    flag = h['flag'][g]
    z = h['z']
    contact = h['echo']

    def delta(a):
        return a - (np.add.reduceat(a, s) / n)[g]

    def rel(name):
        return dyn[:, names.index(name)].astype('d')

    shift = delta(shifts(x, dyn, names, models))
    seen = np.maximum.reduceat(x[:, 8], s)[g] > 0
    old = delta(z + 0.5 * np.log(h['p']))
    fh = rel('f_hit') > 0
    bh = rel('b_hit') > 0
    y = rel('f_maxsignal')
    lift = rel('f_maxraw')
    past = rel('b_maxsignal')
    q = rel('f_raw')
    t = rel('f_dt')
    later = flag >= 2
    strength = rel('f_strength')
    valid = fh & ((rel('f_clock') > 0) | (rel('f_count') >= 3))
    strong = (strength > 3) & fh
    inc = (lift > 0.009) & fh
    dec = (rel('f_minraw') < -0.01) & fh
    delay = (t > 4.1) & (t < 8.5)
    quiet = fh & (~inc) & (~dec)
    consistency = rel('f_peer')
    now = x[:, 4]
    prior = -0.5 * np.log(h['p'])
    asset = dict(
        shift=shift,
        both=shift * (flag == 3),
        history=shift * seen,
        old=old,
        origin=old * later,
        prior=delta(prior),
        slope=delta(prior) * later,
        prior_hi=delta(prior) * (now > 0.174),
        echo=contact * 8,
        contact=8 * contact * later,
        click=y,
        first=y * (~bh),
        repeat=y * bh,
        post=past,
        high=inc,
        delayed=delay * inc,
        rising=(q > 0.015) & valid,
        falling=dec,
        other=rel('f_otherwin'),
        near=rel('b_otherwin'),
        signal=(lift * 35).clip(-2, 3),
        reveal=(rel('f_maxdist') * 35).clip(-2, 3),
        growth=rel('f_maxz').clip(-1, 4),
        same=quiet,
        timed=quiet * delay,
        trust=valid * quiet,
        precise=valid * inc,
        constant=rel('f_stable') * consistency,
        visited=bh,
        seen=bh * fh,
        multiple=rel('b_num').clip(0, 4),
        previous=rel('b_raw').clip(-0.06, 0.06) * 15,
        divergent=rel('b_maxdist').clip(-0.06, 0.06) * 15,
        earlier=rel('b_stable'),
        matched=rel('f_same'),
        cert=strong,
        confidence=consistency,
        overlap=rel('f_size'),
        clock=rel('f_clock'),
        next=rel('next_close_improve'),
        last=rel('prev_close_improve'),
        nextchoice=rel('next_choice_title'),
        prevchoice=rel('prev_choice_title'),
        nextprice=rel('next_close_price_gain').clip(-2, 2),
        prevprice=rel('prev_close_price_gain').clip(-2, 2),
    )

    assert list(asset) == list(calibration)
    values = np.column_stack(list(asset.values())).astype('f')
    values -= (np.add.reduceat(values, s, axis=0) / n[:, None]).astype('f')[g]
    correction = values @ np.array(list(calibration.values()), 'f')
    extra = np.where(flag == 2, 0.35 * (shift + contact), 0.25 * (now <= 0.174) * shift)
    return z + np.where(flag < 2, contact, 0.55 * correction + extra)


def predict(d, models):
    with np.load(folder / f'base{d}.npz') as raw:
        h = dict(raw)
    a = material(d)
    np.testing.assert_array_equal(a['n'], h['n'])
    dyn, names = features(a, np.ones(len(h['n']), bool))
    del a
    z = rerank(h, static(d), dyn.astype('f2'), names, models)
    assert np.isfinite(z).all()
    f = source(d, ['search_id', 'item_id'])
    f['score'] = 101 - ranks(z, h['n'])
    return f


def main():
    models = [lgb.Booster(model_file=str(folder / f'{mode}.txt')) for mode in modes]
    frames = []
    for d in range(8, 13):
        frames.append(predict(d, models))
        print('order', d, flush=True)
    pd.concat(frames, ignore_index=True).to_csv(folder / 'choice.csv', index=False)


if __name__ == '__main__':
    main()

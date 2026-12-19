import gc
import re
import sys
from collections import defaultdict
from functools import lru_cache
from time import monotonic

from base6 import active, cache, np, pd, root, sizes

from ranking.history import links, profile

axes = {
    'gender': 'жен/девоч/девуш/дамск/девк муж/мальч/парн/мужч',
    'age': 'детск/ребен/малыш/мальч/девоч/грудни/подрост/дошкол/новорож взросл/мужск/женск',
    'season': 'зим/утепл/пухов/тепл/мехов/шуб/дублен/лыжн летн/пляж демисез/весен/осен/деми',
    'face': 'передн/спереди/фронтал задн/сзади',
    'side': 'лев/левая/левой/слева/left прав/справа/right',
    'vertical': 'верхн/сверху нижн/снизу',
    'inner': 'внутрен/салонн наруж/внеш',
    'state': 'новый/новое/новая/новые/новень/неиспольз/запечат/ненош/новех/заводск бу/бушн/подерж/пробег/ношен/пользован/бэу сломан/дефект/неисправ/разбит/ремонт/поврежд',
    'genuine': 'оригин/оридж/фирмен/подлин/original/аутентич реплик/копи/аналог/неориг/паль',
    'fabric': 'норк/нороч дублен/овчин песц/песец/лиса/лисий кожан/кожи/кожа/замш шерст/кашемир вязан/трикот хлопок/хлопк/джинс шелк/шелков эко/искусствен',
    'colour': 'черн/black бело/белый/белая/белые/white серы/серая/серое/серебр/gray/grey красн/red зелен/хаки/green/оливк синя/синий/синее/синие/голуб/blue розов/pink корич/brown бежев/песоч/beige желт/yellow фиолет/сирен',
    'origin': 'итал/ital турец/турци герма/немец япон/japan корей/кореи китай/china ссср/совет/ussr',
    'tire': 'липуч/нешип/фрикц шип/шипован всесез летн',
    'shape': 'мини/mini макс/max/ultra/ультра про/pro лайт/lite/слат slim супер/super плюс/plus air/эйр',
    'service': 'аренд/прокат/сдам/сдается/сдаю продам/продаю/продаж/продается выкуп/скуп/куплю/покупа ремонт/замен/почин/установк/запчаст',
    'type': 'чех/стекл/аксесс/защит/накладк/шлейф/подстав/держател/адаптер/футляр/коробк/упаков/креплен/кабел/пульт/заряд комплект/набор/пакет/сборк/лот/партия/оптом/сборе',
    'piece': 'одиноч/поштуч/один/штуч пара/пару/пары/парой/две/два/парами набор/оптом/пакет/лот/комплект/сразу',
    'category': 'ботин/ботил/боты сапог/полусап/угги/валенк туфл/лофер/босон кроссов/кроссы/кед куртк/курточ/пухов/парка/ветров пальто/шуб/дублен комбин/комбез/полукомб костюм/комплект/набор свитер/свитшот/кофт/джемп/толстов плать/сараф юбк/штан/брюк/джинс сумк/рюкз/клатч шапк/шарф/перчат футбол/блуз/рубашк',
    'auto': 'диски/диск/литье/литые резин/шин/покрыш/автошин колес/колесо бампер фар/фонар зеркал двер/дверь капот/крыло двигат/мотор',
    'device': 'смартфон/телефон/айфон/iphone планшет/ipad/айпад ноутбук/макбук/macbook компьютер/комп/пк монитор видеокарт системн науш/airpods/аирпод телевиз/тв',
    'brand': 'apple/айфон/iphone/эппл/эпл/айпад/ipad/макбук/macbook самсун/samsung galaxy/галакс/гэлакс сяоми/ксяоми/сяоми/xiaomi/редми/redmi хонор/honor huawei/хуаве найк/найки/nike адида/adidas/адидас зара/zara lime/лайм toyota/тойот хендай/хундай/hyundai киа/kia ваз/лада/lada ниссан/nissan форд/ford рено/renault volkswagen/фольксваген мерседес/mercedes бмв/bmw playstation/ps/плейстейшен/сони/sony xbox/иксбокс nintendo/нинтендо',
}
exact = frozenset(
    'red blue black white ps air max plus pro fe xr se xl one ti красн бу тв пк мини лев прав синя лев два серая пара белая шип про новый новые новая новое ссср ваз киа лада короб'.split()
)
tagged = defaultdict(list)
for idx, (axis, spec) in enumerate(axes.items()):
    for group, part in enumerate(spec.split()):
        for stem in part.split('/'):
            tagged[stem[:2]].append((stem, 1 << group, idx))
words = re.compile(r'[а-яa-z]+|[0-9]{1,6}(?:[.,][0-9])?')
range_re = re.compile(r'(?<!\d)(\d{2,4})\s*(?:-|/|до)\s*(\d{2,4})(?!\d)')
used_re = re.compile(r'\bб\s*[/.-]?\s*у\b')
size_re = re.compile(r'\b([2-5]?[xsml]{1,4})\b')
code_re = re.compile(r'\b([а-яa-z]{1,6})[ .-]?(\d{1,5})(?:\s*([a-zа-я]{1,3}))?\b')
model_re = re.compile(r'^[1-9]\d*(?:[.,][0-9])?$')
u = len(axes)


@lru_cache(maxsize=90000)
def parse(text):
    t = used_re.sub('бу', text.lower().replace('ё', 'е').replace('\u2013', '-').replace('\u2014', '-'))
    vals = [0] * u
    nums = set()
    for w in words.findall(t):
        if model_re.fullmatch(w):
            x = float(w.replace(',', '.'))
            if x <= 10000:
                nums.add(x)
        else:
            for pre, bit, i in tagged.get(w[:2], ()):
                if w == pre or (w.startswith(pre) and pre not in exact):
                    vals[i] |= bit
    span = set()
    for a, b in range_re.findall(t):
        a, b = int(a), int(b)
        if 16 <= a <= b and b - a <= (30 if a >= 1950 else 15):
            span.update(range(a, b + 1))
    codes = {
        (a, b)
        for a, b, c in code_re.findall(t)
        if a not in ['на', 'от', 'до', 'за', 'из', 'для', 'по', 'и', 'с', 'в', 'бу']
    }
    sizes_ = {
        v
        for v in size_re.findall(t)
        if v in ['xxs', 'xs', 's', 'm', 'l', 'xl', 'xxl', 'xxxl', '2xl', '3xl', '4xl', '5xl']
    }
    return tuple(vals), frozenset(nums), frozenset(span), frozenset(sizes_), frozenset(codes)


def pair(a, b):
    qa, qnum, qspan, qs, qcode = a
    ta, tnum, tspan, ts, tcode = b
    total = max(1, len(qnum))
    inter = qnum & tnum
    cover = qnum & (tnum | tspan)
    values = tnum | tspan
    if not values or not qnum:
        dist = 10.0
    else:
        dist = min(abs(v - k) for v in qnum for k in values)
    year = {v for v in qnum if 1980 <= v <= 2030}
    size = {v for v in qnum if 15 <= v <= 195}
    base = [
        len(inter) / total,
        len(cover) / total,
        bool(cover - inter),
        bool(qnum and tnum and not cover),
        bool(qnum and qnum <= values),
        len(tnum - qnum),
        len(tspan),
        len(qnum),
        min(dist, 15),
        dist <= 1,
        bool(year & values),
        bool(year and not year & values and tnum),
        bool(size & values),
        bool(size and not size & values and tnum),
        bool(qs & ts),
        bool(qs and ts and not qs & ts),
        bool(qcode & tcode),
        bool(qcode and tcode and not qcode & tcode),
        bool(tnum & qspan),
    ]
    yes = [int(bool(x & y)) for x, y in zip(qa, ta)]
    no = [int(bool(x and y and not x & y)) for x, y in zip(qa, ta)]
    extra = [int(bool(y and not x)) for x, y in zip(qa, ta)]
    return base + yes + no + extra + [sum(yes), sum(no), sum(extra), len([x for x in qa if x])]


numkeys = (
    'number_count number_reach range_ok number_wrong number_exact number_spare width num_query distance close '
    'year_hit year_miss size_hit size_miss letter_hit letter_miss code_hit code_miss inverse'
).split()
keys = (
    numkeys + [tag + '_' + key for tag in ['yes', 'no', 'extra'] for key in axes] + ['matched', 'clash', 'out', 'total']
)
prior = 'yes no extra num range letter code'.split()


def update(ref, doc):
    a, x, m, sz, c = ref
    b, y, n, t, k = doc
    return tuple(r | s for r, s in zip(a, b)), x | y, m | n, sz | t, c | k


def compare(ref, doc):
    a, x, m, sz, c = ref
    b, y, n, t, k = doc
    good = sum(bool(i & j) for i, j in zip(a, b))
    bad = sum(bool(i and j and not i & j) for i, j in zip(a, b))
    ext = sum(bool(j and not i) for i, j in zip(a, b))
    return [good, bad, ext, len(x & y), len(x & n), len(sz & t), len(c & k)]


def collect(d):
    fn = root / f'tags_{d}.parquet'
    if fn.is_file():
        return
    cols = list(profile) + ['search_id', 'title', 'query', 'user_item_views_7d', 'user_logcat_hours_since_view']
    f = pd.read_parquet(cache / f'day_{d}.parquet', columns=cols)
    n = sizes(f.search_id)
    s = np.cumsum(n) - n
    g = np.repeat(np.arange(len(n), dtype='i4'), n)
    q = f['query'].iloc[s].fillna('').to_numpy()
    titles = f.title.fillna('').to_numpy()
    view = f.user_item_views_7d.fillna(0.0).to_numpy()
    parent = {i: j for j, i, depth, pause in links(f, s, g)}
    idx = active(d).index.to_numpy()
    ids = np.unique(g[idx])
    outkeys = keys + [prefix + '_' + k for prefix in ['prior', 'seen'] for k in prior] + ['visited']
    out = np.zeros((len(idx), len(outkeys)), dtype='f')
    cur = 0
    blank = parse('')
    for i in ids:
        query = parse(q[i])
        last = blank
        j = i
        watched = blank
        used = False
        for depth in range(7):
            if depth:
                last = update(last, parse(q[j]))
            sl = slice(s[j], s[j] + n[j])
            observed = titles[sl][view[sl] > 0]
            for title in observed:
                watched = update(watched, parse(title))
                used = True
            if j not in parent:
                break
            j = parent[j]
        for k in range(s[i], s[i] + n[i]):
            v = parse(titles[k])
            obs = pair(query, v)
            first = compare(last, v) if last != blank else [0] * len(prior)
            second = compare(watched, v) if used else [0] * len(prior)
            out[cur] = obs + first + second + [used]
            cur += 1
    assert cur == len(out) and np.isfinite(out).all()
    pd.DataFrame(out, columns=outkeys).to_parquet(fn, index=False, compression='zstd')
    print('tags', d, out.shape, round(out[:, keys.index('clash')].mean(), 5), flush=True)


if __name__ == '__main__':
    for d in map(int, sys.argv[1:]):
        start = monotonic()
        collect(d)
        print('time', round(monotonic() - start, 1), flush=True)
        parse.cache_clear()
        gc.collect()

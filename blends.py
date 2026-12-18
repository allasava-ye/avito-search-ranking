import numpy as np
import pandas as pd

from compare import normal, read, rows, score


def evaluate_plans(plans):
    records = []
    for end, day in [(0, 2), (1, 3)]:
        df, n = rows(end, day)
        predictions = {}
        for plan in plans:
            for tag, step, _ in plan:
                if (tag, step) not in predictions:
                    predictions[tag, step] = read(end, day, tag, step)
        for ranks in [False, True]:
            scaled = {k: normal(v, n, ranks) for k, v in predictions.items()}
            for i, plan in enumerate(plans):
                raw = sum(scaled[tag, step] * w for tag, step, w in plan)
                if len(plan) == 1:
                    if ranks:
                        continue
                    raw = predictions[plan[0][:2]]
                ndcg = score(end, day, raw)
                records.append((i, ranks, day, ndcg.mean()))
    result = pd.DataFrame(records, columns=['mix', 'rank', 'day', 'ndcg'])
    result = result.pivot(index=['mix', 'rank'], columns='day', values='ndcg')
    result['avg'] = (result[2] * 5958 + result[3] * 5938) / 11896
    return result.sort_values('avg', ascending=False)
def candidates():
    a = ('ce-full+idf+semantic+local-42', 65, 1)
    b = ('ce-slim+idf+semantic+local-42', 90, 1)
    c = ('joint_contact-full+idf-42', 80, 1)
    d = ('net-slim+idf+semantic+local-42', 6, 1)
    e = ('ce-full+idf+semantic+local-71', 65, 1)
    f = ('net-slim+idf+semantic+local-71', 6, 1)
    plans = [[a], [b], [c], [d], [e], [f], [a, b], [a, b, c], [a, b, d], [a, b, c, d],
             [a, e, d], [a, b, d, e], [a, b, d, f], [a, d, e, f], [a, b, d, e, f],
             [a, b, c, d, e, f]]
    plans += [[e, c, d], [e, c, d, f], [a, e, c, d, f], [a, b, d, d], [e, b, d], [a, b, e, d, f, c, c]]
    for method, step in [('catreg', 65), ('cat', 65), ('xgb', 40), ('softmax', 65)]:
        plans.append([a, b, d, (method + '-slim+idf+semantic+local-42', step, 1)])
    return plans


if __name__ == '__main__':
    plans = candidates()
    table = evaluate_plans(plans)
    table['models'] = [' '.join(f'{name}@{step}' for name, step, _ in plans[i]) for i, _ in table.index]
    print(table.drop(columns='models').head(12))
    table.to_csv('.cache/blends.csv', float_format='%.8f')

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from final_rank.foundation.common import active
from prepare import cache
from ranking import days

folder = cache / 'sixth/prices'


def change(items, current, previous):
    codes = items.dictionary_encode()
    index = codes.indices.to_numpy()
    size = len(codes.dictionary)
    total = np.zeros(size)
    count = np.zeros(size)
    for seen, price in previous:
        keys = pc.index_in(seen, value_set=codes.dictionary).fill_null(-1).to_numpy()
        valid = keys >= 0
        count += np.bincount(keys[valid], minlength=size)
        total += np.bincount(keys[valid], weights=price[valid], minlength=size)
    cost = total / count.clip(1)
    delta = np.where(count[index] > 0, cost[index] - current, 0.)
    return delta.clip(-1, 1).astype('f')


def build():
    folder.mkdir(exist_ok=True, parents=True)
    previous = []
    for day in days:
        data = pq.read_table(cache / f'day_{day}.parquet', columns=['item_id', 'price'], use_threads=False)
        items = data['item_id'].combine_chunks()
        price = np.log1p(data['price'].to_numpy().astype('f8'))
        if day >= 2:
            index = active(day).index.to_numpy()
            shift = change(items.take(pa.array(index)), price[index], previous)
            np.save(folder / f'{day}.npy', shift)
        previous.append((items, price))


if __name__ == '__main__':
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    build()

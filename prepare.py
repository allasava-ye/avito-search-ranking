import argparse
import gzip
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv


cache = Path('.cache')
default_archive = Path.home() / 'Downloads' / 'DS Bootcamp Classic ML + LLM 27w1.zip'
keys = ['search_id', 'item_id']


def read(archive, name):
    member = next(s for s in archive.namelist() if s.split('/')[-1] == name)
    with archive.open(member) as f:
        source = gzip.GzipFile(fileobj=f) if name.endswith('.gz') else f
        table = csv.read_csv(source, convert_options=csv.ConvertOptions(
            null_values=[''], strings_can_be_null=True,
            column_types={k: pa.string() for k in keys}))
    return table.to_pandas(types_mapper=lambda t: pd.ArrowDtype(t) if pa.types.is_string(t) else None)


def prepare(path):
    cache.mkdir(exist_ok=True)
    pa.set_cpu_count(3)
    with zipfile.ZipFile(path) as archive:
        for name, days, rows, groups in [
            ('train', range(5), 3241272, 95040),
            ('test', range(8, 13), 979632, 29368)
        ]:
            df = read(archive, name + '.csv.gz')
            assert len(df) == rows and set(df.day) == set(days)
            for k in keys:
                assert df[k].notna().all() and df[k].str.fullmatch('[a-f0-9]{24}').all()
            assert df.search_id.is_monotonic_increasing
            assert not ((df.item_id <= df.item_id.shift()) & df.search_id.eq(df.search_id.shift())).any()
            assert not np.isinf(df.select_dtypes('number').to_numpy()).any()
            counts = df.groupby('search_id', sort=False).size()
            assert (len(counts), counts.min(), counts.max(), counts.median()) == (groups, 1, 100, 35)
            assert df.groupby('search_id', sort=False).day.nunique().max() == 1
            if name == 'train':
                assert df.target.value_counts().to_dict() == {0: 3178626, 1: 61078, 3: 1568}
                train_ids = counts.index
                columns = list(df.drop(columns='target'))
                assert len(columns) == 20
                active = df.groupby('search_id', sort=False).target.max() > 0
                assert active.sum() == 31292 and counts[active].sum() == 1052596
            else:
                assert list(df) == columns and not len(counts.index.intersection(train_ids))
                sample = read(archive, 'sample_submission.csv')
                assert df[keys].equals(sample[keys]) and sample.score.eq(0).all()
            print(name, df.shape, 'выдач', groups)
            for day in days:
                part = df.loc[df.day.eq(day)].reset_index(drop=True)
                part.to_parquet(cache / f'day_{day}.parquet', compression='zstd', index=False)
                print(day, len(part), flush=True)
            del df


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, default=default_archive)
    prepare(parser.parse_args().archive)

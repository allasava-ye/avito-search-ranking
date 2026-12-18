import argparse
import base64
import hashlib
import shutil
import subprocess
import sys
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd


keys = ['search_id', 'item_id']
types = dict.fromkeys(keys, 'string[pyarrow]')
packer_hash = 'ef7430f95e26cf49bfa2b3e3346b410b113682aaa3e2cd35d7c0bc249db5b927'
test_hash = 'e67d5baccf816b64fcfcd41adbb07da8ddbd851b570cc7ddff737dcf96ea066c'


def read_scores(path):
    frame = pd.read_csv(path, dtype={**types, 'score': float}, keep_default_na=False,
                        float_precision='round_trip')
    if list(frame) != keys + ['score'] or len(frame) != 979632:
        raise ValueError('проверь колонки и число строк')
    if not np.isfinite(frame.score).all() or frame[keys].eq('').any().any():
        raise ValueError('есть пустой ключ или некорректный скор')
    return frame


def align(sample, test, scores):
    template = pd.read_csv(sample, usecols=keys, dtype=types, keep_default_na=False)
    candidates = pd.read_csv(test, compression='gzip', usecols=keys, dtype=types,
                             keep_default_na=False)
    if not template.equals(candidates):
        raise ValueError('пары в шаблоне и тесте не совпадают')
    frame = template.merge(scores, on=keys, how='left', validate='one_to_one')
    if frame.score.isna().any():
        raise ValueError('не для всех пар есть прогноз')
    return frame


def top10(frame):
    ordered = frame.sort_values(keys)
    sizes = ordered.groupby('search_id', sort=False).size().to_numpy()
    if len(sizes) != 29368 or sizes.max() != 100:
        raise ValueError('изменилось число или размер выдач')
    groups = np.split(-ordered.score.to_numpy(), sizes.cumsum()[:-1])
    return np.concatenate([np.argsort(g, kind='stable')[:10] for g in groups]).astype('u1')


def verify(packed, expected):
    header, digest, body = packed.decode('ascii').splitlines()
    if header != 'BOOTCAMP-TOP10-1' or digest != test_hash:
        raise ValueError('неверный формат или другой набор кандидатов')
    data = zlib.decompress(base64.b64decode(body, validate=True))
    if len(data) != 287393 or data != expected.tobytes():
        raise ValueError('порядок после упаковки не совпадает с прогнозом')


def prepare(archive, predictions, work):
    with ZipFile(archive) as source:
        root = next(n for n in source.namelist() if n.endswith('/pack_submission.py'))
        script = source.read(root)
        if hashlib.sha256(script).hexdigest() != packer_hash:
            raise ValueError('исходный упаковщик изменился')
        (work / 'pack_submission.py').write_bytes(script)
        folder = root.removesuffix('pack_submission.py')
        test = work / 'test.csv.gz'
        with source.open(folder + test.name) as src, test.open('xb') as dst:
            shutil.copyfileobj(src, dst)
        with source.open(folder + 'sample_submission.csv') as sample:
            frame = align(sample, test, read_scores(predictions))

    csv = work / 'submission.csv'
    frame.to_csv(csv, index=False)
    saved = read_scores(csv)
    expected = top10(frame)
    if not saved.equals(frame) or not np.array_equal(expected, top10(saved)):
        raise ValueError('после записи изменились данные или порядок')
    packed = work / 'submission-top10.txt'
    subprocess.run([sys.executable, 'pack_submission.py', csv.name, '--candidates',
                    test.name, '--output', packed.name], cwd=work, check=True)
    verify(packed.read_bytes(), expected)
    return csv, packed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, default=Path('.cache/predictions.csv'))
    parser.add_argument('--output', type=Path, default=Path('result'))
    args = parser.parse_args()
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        files = prepare(args.archive, args.predictions, Path(tmp))
        folder = args.output
        i = 1
        while folder.exists():
            i += 1
            folder = args.output.with_name(f'{args.output.name}-{i}')
        folder.mkdir(parents=True)
        for path in files:
            shutil.move(path, folder / path.name)
    print(f'проверены 979 632 пары и 287 393 позиции, результат в {folder}')


if __name__ == '__main__':
    main()

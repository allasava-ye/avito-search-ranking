import argparse
import os
import time
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch

from prepare import cache

folder = cache / 'v2/cross'
os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', RAYON_NUM_THREADS='2')
revision = '1427fd652930e4ba29e8149678df786c240d8825'
repo = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'


def load():
    from tokenizers import Tokenizer
    from transformers import AutoModelForSequenceClassification

    folder.mkdir(parents=True, exist_ok=True)
    for name in ['config.json', 'tokenizer.json', 'model.safetensors']:
        path = folder / name
        if not path.exists():
            temp = path.with_suffix('.partial')
            urlretrieve(f'https://huggingface.co/{repo}/resolve/{revision}/{name}', temp)
            temp.replace(path)
    tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
    tokenizer.enable_truncation(64)
    gpu = torch.backends.mps.is_available()
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, dtype=torch.float16 if gpu else torch.float32)
    return tokenizer, model.eval().to('mps' if gpu else 'cpu')


@torch.inference_mode()
def score(pairs, tokenizer, model):
    scores = np.empty(len(pairs), dtype='float32')
    for start in range(0, len(pairs), 49152):
        batch = pairs[start:start + 49152]
        tokens = [x.ids for x in tokenizer.encode_batch_fast(batch)]
        lengths = np.array([len(t) for t in tokens])
        order = np.argsort(lengths)
        for i in range(0, len(tokens), 512):
            idx = order[i:i + 512]
            x = np.full((len(idx), lengths[idx[-1]]), 1, dtype='int32')
            for j, k in enumerate(idx):
                x[j, :lengths[k]] = tokens[k]
            ids = torch.from_numpy(x).to(model.device)
            mask = ids.ne(1) if lengths[idx[0]] < x.shape[1] else None
            scores[start + idx] = model(input_ids=ids, attention_mask=mask).logits.flatten().float().cpu().numpy()
    assert np.isfinite(scores).all()
    return scores


def build(day, tokenizer, model):
    before = time.monotonic()
    keys = ['query', 'title']
    fields = keys + (['search_id', 'target'] if day < 5 else [])
    frame = pd.read_parquet(cache / f'day_{day}.parquet', columns=fields)
    out = np.full(len(frame), np.nan, dtype='float32')
    if day < 5:
        frame = frame[frame.groupby('search_id', sort=False).target.transform('max') > 0]
    frame = frame.dropna(subset=keys)
    ids, pairs = pd.factorize(pd.MultiIndex.from_frame(frame[keys]))
    out[frame.index] = score(pairs.tolist(), tokenizer, model)[ids]
    pd.DataFrame({'cross': out}).to_parquet(folder / f'{day}.parquet', index=False)
    print(day, len(pairs), np.nanmean(out), round(time.monotonic() - before, 1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument('days', nargs='*', type=int)
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    days = args.days or [0, 2, 1, 3, 4, *range(8, 13)]
    tokenizer, model = load()
    for day in days:
        if args.refresh or not (folder / f'{day}.parquet').exists():
            build(day, tokenizer, model)
            if model.device.type == 'mps':
                torch.mps.empty_cache()

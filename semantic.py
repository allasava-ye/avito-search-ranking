import argparse
import os
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve

cache = Path('.cache')
weights = cache / 'semantic_e5'
os.environ.update(HF_HOME=str(weights), HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                  OMP_NUM_THREADS='2', RAYON_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from tokenizers import Tokenizer
from transformers import AutoModel


def download():
    revision = '614241f622f53c4eeff9890bdc4f31cfecc418b3'
    url = f'https://huggingface.co/intfloat/multilingual-e5-small/resolve/{revision}/'
    weights.mkdir(exist_ok=True, parents=True)
    for name in ['config.json', 'tokenizer.json', 'model.safetensors']:
        path = weights / name
        if not path.exists():
            temp = path.with_suffix('.part')
            urlretrieve(url + name, temp)
            temp.replace(path)


@torch.inference_mode()
def encode(texts, prefix, model, tokenizer):
    result = np.empty((len(texts), model.config.hidden_size), dtype='float32')
    for start in range(0, len(texts), 32768):
        group = [prefix + s for s in texts[start:start + 32768]]
        ids = [s.ids for s in tokenizer.encode_batch_fast(group)]
        lengths = np.array(list(map(len, ids)))
        order = lengths.argsort(kind='stable')
        for i in range(0, len(ids), 256):
            idx = order[i:i + 256]
            width = lengths[idx[-1]]
            tokens = np.ones((len(idx), width), dtype='int32')
            for j, k in enumerate(idx):
                tokens[j, :lengths[k]] = ids[k]
            batch = torch.from_numpy(tokens).to(model.device)
            mask = None if lengths[idx[0]] == width else batch.ne(1)
            hidden = model(batch, attention_mask=mask).last_hidden_state
            if mask is not None:
                hidden = hidden * mask.unsqueeze(-1)
            vectors = torch.nn.functional.normalize(hidden.sum(1).float(), dim=1)
            result[start + idx] = vectors.cpu().numpy()
    assert np.isfinite(result).all()
    return result


def score(day, model, tokenizer):
    cols = ['query', 'title']
    if day < 5:
        cols += ['search_id', 'target']
    frame = pd.read_parquet(cache / f'day_{day}.parquet', columns=cols, dtype_backend='pyarrow')
    scores = np.full(len(frame), np.nan, dtype='float32')
    if day < 5:
        frame = frame.loc[frame.groupby('search_id', sort=False).target.transform('max') > 0]
    frame = frame.dropna(subset=['query', 'title'])
    qi, queries = pd.factorize(frame['query'])
    ti, titles = pd.factorize(frame.title)
    q = encode(queries.tolist(), 'query: ', model, tokenizer)
    t = encode(titles.tolist(), 'passage: ', model, tokenizer)
    for start in range(0, len(qi), 4096):
        sl = slice(start, start + 4096)
        scores[frame.index[sl]] = np.einsum('ij,ij->i', q[qi[sl]], t[ti[sl]])
    assert np.isfinite(scores).sum() == len(frame)
    output = cache / f'semantic_{day}.parquet'
    temp = output.with_suffix('.part')
    pd.DataFrame({'sem_cos': scores}).to_parquet(temp, index=False)
    temp.replace(output)
    print('день', day, 'текстов', len(q) + len(t), 'пар', len(frame),
          'среднее', round(float(np.nanmean(scores)), 4), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('days', nargs='*', type=int, default=[0, 2, 1, 3, 4, 8, 9, 10, 11, 12])
    days = parser.parse_args().days
    download()
    pa.set_cpu_count(2)
    torch.set_num_threads(2)
    gpu = torch.backends.mps.is_available()
    tokenizer = Tokenizer.from_file(str(weights / 'tokenizer.json'))
    tokenizer.enable_truncation(64)
    model = AutoModel.from_pretrained(weights, local_files_only=True,
                                      dtype=torch.float16 if gpu else torch.float32)
    model.eval().to('mps' if gpu else 'cpu')
    for day in days:
        start = perf_counter()
        score(day, model, tokenizer)
        if gpu:
            torch.mps.empty_cache()
        print('секунд', round(perf_counter() - start, 1), flush=True)

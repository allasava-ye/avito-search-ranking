import os

os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TRANSFORMERS_OFFLINE='1', RAYON_NUM_THREADS='2')
import gc
import sys
from time import monotonic

from base6 import active, cache, np, pd, root, sizes

from semantic import AutoModel, Tokenizer, encode, torch, weights


def run(d, model, tokenizer):
    name = root / f'text_{d}.npz'
    if name.exists():
        return
    t = monotonic()
    f = active(d, 'query title')
    n = sizes(f.search_id)
    qi, query = pd.factorize(f['query'].iloc[n.cumsum() - n].fillna(''))
    ti, title = pd.factorize(f.title.fillna(''))
    q = encode(query.tolist(), 'query: ', model, tokenizer)
    v = encode(title.tolist(), 'passage: ', model, tokenizer)
    cos = pd.read_parquet(cache / f'semantic_{d}.parquet', columns=['sem_cos']).loc[f.index, 'sem_cos'].to_numpy()
    idx = np.repeat(qi, n)
    scores = np.empty(len(f))
    for j in range(0, len(f), 4096):
        sl = slice(j, j + 4096)
        scores[sl] = np.einsum('ij,ij->i', q[idx[sl]], v[ti[sl]])
    error = abs(scores - cos)
    print(
        d,
        q.shape,
        v.shape,
        'seconds',
        round(monotonic() - t, 1),
        'cosine error',
        np.nanquantile(error, [0.5, 0.99, 1]),
        flush=True,
    )
    assert np.nanmean(error) < 0.002
    temp = name.with_suffix('.part.npz')
    np.savez(temp, q=q[qi].astype('f2'), t=v.astype('f2'), ix=ti.astype('i4'))
    temp.replace(name)
    if model.device.type == 'mps':
        torch.mps.empty_cache()


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    gpu = torch.backends.mps.is_available()
    tokenizer = Tokenizer.from_file(str(weights / 'tokenizer.json'))
    tokenizer.enable_truncation(64)
    model = AutoModel.from_pretrained(weights, local_files_only=True, dtype=torch.float16 if gpu else torch.float32)
    model.eval().to('mps' if gpu else 'cpu')
    for day in map(int, sys.argv[1:]):
        run(day, model, tokenizer)
        gc.collect()

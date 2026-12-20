import re
import sys
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from sklearn.feature_extraction.text import HashingVectorizer
from market15 import source,root,labels,split,ideal,evaluate
from trees15 import result

words = re.compile('[a-zа-я]+|[0-9]+').findall

def tokens(query,title):
    q = words(query)
    t = words(title)
    known = {w[:5] for w in q}
    rest = [w[:5] for w in t if w[:5] not in known]
    out = ['t'+w[:6] for w in t] + ['x'+w for w in rest]
    out.extend('p'+x+'_'+y for x,y in zip(t,t[1:]))
    if t:
        out.append('f'+t[0][:6])
    if q:
        out.extend('i'+q[0][:5]+'_'+word for word in rest)
    if len(q)>1:
        out.extend('match'+w[:5] for w in t if w[:5] in known)
    return ' '.join(out)

def build(d):
    f = source(d)
    def clean(s):
        return s.fillna('').str.lower().str.replace('ё','е',regex=False).to_numpy()
    a = clean(f['query'])
    t = clean(f.title)
    hv = HashingVectorizer(n_features=2**18,lowercase=False,tokenizer=str.split,
                            token_pattern=None,dtype=np.float32,norm=None,binary=False)
    x = hv.transform(tokens(q,r) for q,r in zip(a,t))
    x.data = np.sign(x.data)
    sparse.save_npz(root/f'words_{d}.npz',x,compressed=False)
    print(d,x.shape,x.nnz,flush=True)

def read(days):
    return sparse.vstack([sparse.load_npz(root/f'words_{d}.npz') for d in days]).tocsr()

def train(d):
    days,test=split(d)
    x=read(days)
    y,n=labels(days)
    start=n.cumsum()-n
    a=y/np.repeat(ideal(y,n),n)
    mass=np.add.reduceat(a,start).repeat(n)
    def objective(w):
        s=x @ w.astype('f')
        e=np.exp(s.astype(float))
        z=np.add.reduceat(e,start).repeat(n)
        loss= -(a*(s-np.log(z))).sum() + 10*(w@w)
        r=(mass*e/z-a).astype('f')
        grad=x.T@r+20*w
        return float(loss),grad.astype(float)
    fit=minimize(objective,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options=dict(maxiter=35,maxcor=5))
    print(d,fit.fun,fit.nit,flush=True)
    del x
    z=np.concatenate([read([j])@fit.x.astype('f') for j in test])
    y,n=labels(test)
    result('words',d,z,y,n)


if __name__ == '__main__':
    for d in map(int,sys.argv[2:]):
        if sys.argv[1]=='prep':
            build(d)
        else:
            train(d)

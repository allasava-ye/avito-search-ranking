from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from rank15 import local,center
from market15 import labels,split,ideal
path = Path('.cache/sixteenth')

def signals(d,n):
    b=local(d,n)
    t=center(np.load(path/'semantic'/f'score_{d}.npy'),n)
    p=center(np.load(path/'personal'/f'score_{d}.npy'),n)
    return b,t,p

def design(d):
    y,n=labels(split(d)[1])
    i=n.cumsum()-n
    g=np.arange(len(n)).repeat(n)
    b,t,p=signals(d,n)
    z=.4*b+.4*t+.2*p
    fields='p_z p_pct age_z age_pct price_z distance_pct distance budget item repeat ratio recall exact nmiss len_z strength_z p_gap p_med'.split()
    f=pd.concat([pd.read_parquet(f'.cache/fifteenth/market_{j}.parquet',columns=fields) for j in split(d)[1]],ignore_index=True)
    m={k:f[k].to_numpy() for k in f}
    def mid(x):
        return x-(np.add.reduceat(x,i)/n)[g]
    def hi(x):
        return np.maximum.reduceat(x,i)[g]
    def normal(x):
        v=mid(x)
        return np.clip(v / (np.sqrt(np.add.reduceat(v*v,i)[g]/n[g])+.001),-3,3)
    def place(x):
        idx=np.lexsort((-x,g))
        pos=np.empty(len(y))
        pos[idx]=np.arange(len(y))-i.repeat(n)
        return pos
    rank=place(z)
    leading=hi(z)
    q=normal(z)
    low=m['age_pct']-.5
    strength=m['strength_z']
    price=m['price_z']
    budget=m['distance_pct']-.5
    seen=m['repeat']
    score_gap=leading-z
    agree=np.minimum(normal(b),np.minimum(normal(t),normal(p)))
    spread=np.maximum(normal(b),np.maximum(normal(t),normal(p)))-agree
    features=[b,t,p,z,q,b-t,b-p,z-t,agree,spread,
              (rank==0),(rank==1),(rank<=4),(rank<=9),np.exp(-rank/3),
              np.log1p(rank),np.tanh(score_gap),mid(hi(q)-q),m['p_pct'],m['p_z'],
              m['p_gap']*15,m['p_med']*15,low,price,abs(price),m['age_z'],budget,
              np.clip(m['budget'],-3,3),m['distance'],seen*2,m['item'],strength,m['ratio'],
              m['len_z'],m['recall'],m['nmiss'],m['exact']]
    x = np.array(features,'f').T.copy().clip(-4,4)
    return x,z,n,y

def calibrate(d):
    x,z,n,y = design(d)
    start = n.cumsum()-n
    weight = y/ideal(y,n).repeat(n)
    mass = np.add.reduceat(weight,start).repeat(n)

    def loss(w):
        s = z+x@w.astype('f')
        exp = np.exp(s)
        total = np.add.reduceat(exp,start).repeat(n)
        value = weight@(np.log(total)-s)+125*(w@w)
        grad = x.T@(exp*mass/total-weight).astype('f')+250*w
        return float(value),grad

    fit = minimize(loss,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options=dict(maxiter=45))
    return fit.x.astype('f')

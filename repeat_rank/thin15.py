import sys
import numpy as np
import pandas as pd
from market15 import sizes,labels,root,split,evaluate

def lookup(d):
    cols = ['search_id','item_id','item_age_days','user_views_7d','pctr','location_id']
    if d<5:
        cols.append('target')
    f = pd.read_parquet(f'.cache/day_{d}.parquet',columns=cols)
    n = sizes(f.search_id)
    g = np.repeat(np.arange(len(n)),n)
    active = np.maximum.reduceat(f.pop('target').to_numpy(),n.cumsum()-n)>0 if d<5 else np.ones(len(n),bool)
    ids = pd.factorize(f.item_id)[0]
    user = f.user_views_7d.fillna(-1).to_numpy('i')
    age = f.item_age_days.to_numpy()
    idx = np.lexsort((np.arange(len(f)),age,user,ids))
    return n,g,active,ids,user,age,idx,f.pctr.to_numpy(),f.location_id.to_numpy()

def link(data,mask):
    n,g,active,ids,user,age,idx,p,city=data
    rows = mask[g]
    ix = idx[rows[idx]]
    left,right=ix[:-1],ix[1:]
    same = (ids[left]==ids[right]) & (user[left]==user[right]) & (user[left]>=0)
    left,right = left[same],right[same]
    future=np.full(len(p),-1)
    past=np.full(len(p),-1)
    future[left] = right
    past[right] = left
    now = np.flatnonzero(rows)
    j=future[now]
    i=past[now]
    rep=j>=0
    z=np.round(np.where(rep,p[j]-p[now],0),5)
    last=np.round(np.where(i>=0,p[i]-p[now],0),5)
    later=np.round(np.where((future[j]>=0)&rep,p[future[j]]-p[now],0),5)
    dt=np.where(rep,abs(age[j]-age[now])*86400,0)
    a = mask & active
    return dict(z=z,rep=rep,near=city[j]==city[now],when=dt,high=p[now]>.174,later=later,
                last=last,before=i>=0,previous=city[i]==city[now]),n[mask],active[mask],np.repeat(a,n)[active[g]]

def boosts(c):
    z,rep,near,when,high,later,last,before,previous = c.values()
    rise=np.clip((z-.007)/.015,0,1)
    fade=np.clip((-z-.007)/.012,0,1)
    unusual=high&(z>.04)&(z<.069)
    after=np.clip((later-.009)/.014,0,1)*(abs(z)<.009)
    penalty=(rep&(abs(z)<.009))*(.38+.62*np.clip((when-35)/110,0,1))
    add=3.55*rise*(1-.35*unusual)+fade*(.45+1.05*high)*(.45+.55*(when>75))
    add-=1.35*penalty
    add*=np.where(near,1,.6)
    add+=2.45*after
    prior=(.55*(abs(last)>.012)-.22*(before&(abs(last)<.004)))*previous
    return add+prior

def profile(c,n):
    start=n.cumsum()-n
    return [np.maximum.reduceat(v,start).mean() for v in (c['rep'],c['z']>.01,c['z']>.02,c['z']<-.01)]

def run():
    data = lookup(4)
    y,n=labels([4])
    from rank15 import local
    b = local(4,n)
    rng = np.random.default_rng(116)
    out = []
    for rate in [1,.75,.5,.4,.31,.25]:
        for it in range(1 if rate==1 else 18):
            subset=rng.random(len(data[0]))<rate
            c,k,active,rows=link(data,subset)
            z=boosts(c)[active.repeat(k)]
            u = evaluate(y[rows],k[active],b[rows])
            v = evaluate(y[rows],k[active],b[rows]+z)
            out.append((rate,it,len(k),active.sum(),*profile(c,k),u.mean(),v.mean(),(v-u).mean()))
        print(rate,np.round(np.mean([r for r in out if r[0]==rate],0),6),flush=True)
    for d in range(8,13):
        data=lookup(d)
        c,k,*_=link(data,np.ones(len(data[0]),bool))
        print(d,len(k),np.round(profile(c,k),5),flush=True)
        out.append((d,0,len(k),None,*profile(c,k),None,None,None))
    pd.DataFrame(out,columns='fraction_or_day trial searches active repeat up1 up2 down plain policy delta'.split()).to_csv(root/'thin.csv',index=False)

if __name__ == '__main__':
    run()

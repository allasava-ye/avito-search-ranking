import numpy as np
from thin15 import lookup,link,boosts
from rank15 import local
from market15 import ideal,labels

def block(data,mask):
    c,k,active,rows=link(data,mask)
    n,g,_,ids,user,age,idx,p,_=data
    sub=mask[g]
    ix=idx[sub[idx]]
    l,r=ix[:-1],ix[1:]
    same=(ids[l]==ids[r])&(user[l]==user[r])&(user[l]>=0)
    l,r=l[same],r[same]
    future=np.full(len(p),-1)
    past=np.full(len(p),-1)
    future[l]=r
    past[r]=l
    a=np.flatnonzero(sub)
    ix=active.repeat(k)
    group=k.cumsum()-k
    rep=c['rep']
    before=c['before']
    keep=(before|rep)&ix
    z=c['z'][keep]
    h=a[keep]
    low=p[h]
    def groupval(v):
        return np.maximum.reduceat(v,group).repeat(k)[keep]
    def agg(v):
        return np.add.reduceat(v,group).repeat(k)[keep]
    def pair(src,dst):
        if not len(src):
            return [np.zeros(len(h))]*5
        order=np.argsort(src,kind='stable')
        x=src[order]
        y=dst[order]
        pair=g[x]*len(k)+g[y]
        _,j,count=np.unique(pair,return_inverse=True,return_counts=True)
        diff=(p[y]-p[x])
        changes=np.abs(diff)
        v=np.bincount(j,weights=diff)[j]
        scales=np.bincount(j,weights=np.minimum(changes,.01))[j]
        nums=count[j]
        br=np.bincount(j,weights=changes>.01)[j]
        size=(nums-1).clip(1)
        avg=(v-diff)/size
        ix=np.searchsorted(x,h)
        ix=np.minimum(ix,len(x)-1)
        ok=x[ix]==h
        return [np.where(ok,f[ix],0) for f in [nums,diff-avg,avg,(scales-np.minimum(changes,.01))/size,br-(changes>.01)]]
    q=future[h]
    q2=future[q]
    q3=future[q2]
    prev=past[h]
    back=past[prev]
    def change(q,ok):
        return np.where(ok,p[q]-low,0)
    def elapsed(q,ok):
        return np.where(ok,abs(age[q]-age[h])*86400.,0.)
    r2=(q>=0)&(q2>=0)
    r3=r2&(q3>=0)
    r0=(prev>=0)&(back>=0)
    dt=c['when'][keep]
    high=c['high'][keep]
    recent=c['last'][keep]
    later=c['later'][keep]
    last_time=elapsed(prev,prev>=0)
    features=[low,high,z,abs(z),z/np.maximum(low,.02),dt,q>=0,c['near'][keep]&(q>=0),
              r2,later,elapsed(q2,r2),r3,change(q3,r3),elapsed(q3,r3),
              recent,abs(recent),prev>=0,last_time,(prev>=0)&c['previous'][keep],
              r0,change(back,r0),elapsed(back,r0),z*recent,abs(z-recent),abs(later-z),
              agg(rep),agg(before),agg(c['z']>.01),agg(c['z']<-.01),groupval(c['z'])-z,
              groupval(abs(c['z'])),groupval(abs(c['last'])),*pair(l,r),*pair(r,l)]
    flag=np.maximum.reduceat(before,group).astype('i1')+2*np.maximum.reduceat(rep,group)
    return rows,k[active],boosts(c)[ix],flag[active],keep[ix],np.asarray(features,'f').T.copy()

def fit(d):
    import lightgbm as lgb
    data=lookup(d)
    _,n,_,_,hit,x=block(data,np.ones(len(data[0]),bool))
    y,_=labels([d])
    b=local(d,n)
    start=n.cumsum()-n
    target=y/ideal(y,n).repeat(n)
    intercept=np.log(np.add.reduceat(target,start)/np.add.reduceat(np.exp(b),start)).repeat(n)+b
    q=intercept[hit]
    l=lgb.Dataset(x,label=target[hit],init_score=q)
    config=dict(verbosity=-1,learning_rate=.07,num_leaves=9,min_data_in_leaf=140,num_threads=2,
                seed=65,lambda_l2=5,max_bin=70,feature_fraction=.83,deterministic=True,force_col_wise=True,objective='cross_entropy')
    return lgb.train(config,l,num_boost_round=78)

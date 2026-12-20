import numpy as np
from sklearn.linear_model import LogisticRegression
from base17 import get, sample, folder
from rank15 import center, load, ranks
from thin15 import link
from metric import ideal

def experts(d,n):
    cols=[]
    s=n.cumsum()-n
    for name in ['behaviour/past','lex/gb_135','lex/rank_170','click180','words','personal','semantic']:
        if name in ['personal','semantic']:
            a=np.load(f'.cache/sixteenth/{name}/score_{d}.npy')
        else:
            a=load(d,name)
        z=center(a,n)
        z=z/np.sqrt(np.add.reduceat(z*z,s)/n+.01).repeat(n)
        cols.extend([z,ranks(z,n)/10])
    return np.column_stack(cols).astype('f')

def pairs(n,raw,t,X,old,new,flag,a,b):
    s=n.cumsum()-n
    g=np.arange(len(n)).repeat(n)
    u=np.flatnonzero((a<=10)&(b>10))
    i=u.repeat(5)
    j=np.lexsort((b,g))[s[g[u],None]+np.arange(5,10)].ravel()
    q=g[i]
    scale=np.where(flag[q]==0,.40,1)
    gap=(new[i]-new[j])*scale
    fav=old[i]-old[j]
    features=[b[i]-10,10-b[j],a[i],a[j],a[j]-a[i],b[i]-b[j],flag[q],n[q],gap,fav,
              gap+fav,raw[i]-raw[j],t[i]-t[j],old[i]-raw[i],old[j]-raw[j],
              new[i]*scale-t[i],new[j]*scale-t[j],np.bincount(q,minlength=len(n))[q]/5]
    x=np.column_stack([*features,X[i]-X[j]]).astype('f')
    return x,i,j,q

def learn():
    y,n,t,c,b=get(2)
    _,old,new,flag,a,r=sample(2)
    x,i,j,q=pairs(n,b,t,experts(2,n),old,new,flag,a,r)
    w=abs(y[i].astype('f')-y[j])/ideal(y,n)[q]
    w*=np.where(a[j]>10,2.,.5)
    use=w>0
    sd=x[use].std(0).clip(.05)
    model=LogisticRegression(C=.007,max_iter=400)
    model.fit(np.clip(x[use]/sd,-8,8),(y[i]>y[j])[use],sample_weight=w[use])
    return model,sd

def shift(data,mask):
    c,n,act,_=link(data,mask)
    u=act.repeat(n)
    p=data[7][mask[data[1]]][u]
    z=c['z'][u]
    high=c['high'][u]
    def sigmoid(x):
        return 1/(1+np.exp(-np.clip(x,-30,30)))
    fall=high*(z<-.009)*sigmoid((-z-.018)/.003)*sigmoid((z+.036)/.003)
    drop=1.35*fall-1.12*(high&(z<-.041))
    jump=(z>.04)&(z<.069)&high
    peak=np.exp(-.5*((z-.05)/.007)**2)*np.exp(-.5*((p-.23)/.014)**2)
    return drop+1.1*jump-2.7*peak*c['rep'][u]

def propose(model,n,raw,t,X,old,new,flag,a,r):
    clf,sd=model
    x,i,j,q=pairs(n,raw,t,X,old,new,flag,a,r)
    if not len(x):
        return i,j
    val=clf.decision_function(np.clip(x/sd,-8,8))
    o=np.flatnonzero(r[j]>=7)
    h=o[np.lexsort((-val[o],q[o]))]
    top=h[np.r_[True,np.diff(q[h])>0]]
    pick=top[np.argsort(-val[top],kind='stable')]
    return i[pick],j[pick]

def swap(z,i,j,rate=.25):
    chosen=int(rate*len(i))
    l,r=i[:chosen],j[:chosen]
    result=z.copy()
    result[l],result[r]=z[r],z[l]
    return result

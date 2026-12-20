from core18 import *
from sklearn.linear_model import LogisticRegression

def options(h):
    s,g=groups(h)
    a,b,r=h['a'],h['b'],h['r']
    u=np.flatnonzero(((a<=10)|(b<=10))&(r>10))
    i=u.repeat(5)
    j=np.lexsort((r,g))[s[g[u],None]+np.arange(5,10)].ravel()
    return i,j,g[i]

def features(h,m,t,raw):
    i,j,q=options(h)
    s,g=groups(h)
    a,b,r,n,old,z,v,p,new=[h[k] for k in ['a','b','r','n','old','z','v','p','recent']]
    u=h['rows']
    t,raw=t[u],raw[u]
    ix=m[u[i]]
    jx=m[u[j]]
    vote=(ix[:,1::2]<=1).mean(1)-(jx[:,1::2]<=1).mean(1)
    agree=(ix[:,::2]>jx[:,::2]).mean(1)
    out=[a[i],a[j],b[i],b[j],r[i],r[j],a[i]-a[j],b[i]-b[j],r[i]-r[j],
         old[i]-old[j],z[i]-z[j],v[i]-v[j],new[i]-new[j],t[i]-t[j],raw[i]-raw[j],
         vote,agree,h['f'][q],n[q],a[i]<=10,b[i]<=10,a[j]<=10,b[j]<=10,
         a[i]==10,b[i]==7,(a[i]<=10)&(b[i]<=10),r[j]==10,r[i]==11]
    for f in [old-raw,new-t,z-new,v-z,p,p>.17]:
        out.extend([f[i],f[j]])
    return i,j,q,np.column_stack([*out,ix-jx,ix,jx]).astype('f')

def fit():
    y,n,t,c,b=get(2)
    _,old,new,flag,_,_=sample(2)
    data=lookup(2)
    h=assemble(learn(),data,np.ones(len(data[0]),bool),old,new,flag,n,t,b,experts(2,n))
    h['rows']=np.arange(len(y))
    for key in ['a','b','r']:
        h[key]=h[key].astype('i2')
    for key in ['old','z','v','recent']:
        h[key]=h[key].astype('f')
    i,j,q,x=features(h,experts(2,n),t,b)
    y=y.astype(float)
    reg=ideal(y,n)
    cnt=np.add.reduceat(((h['r']<=10)&(y>0)).astype(int),n.cumsum()-n)
    w=abs(y[i]-y[j])/reg[q]
    other=(cnt[q]-(y[j]>0))>0
    use=w>0
    targets=(y[i]>y[j])[use]
    result={}
    for name,wt in [('score',w),('hit',w*np.where(other,.15,1))]:
        for width in [17]:
            a=x[use,:width]
            sd=a.std(0).clip(.05)
            clf=LogisticRegression(C=.012,max_iter=500).fit((a/sd).clip(-8,8),targets,sample_weight=wt[use])
            result[name+str(width)]=(clf,sd)
    return result

def proposals(h,m,t,raw,models):
    i,j,q,x=features(h,m,t,raw)
    a,b,r=h['a'],h['b'],h['r']
    scores={}
    if not len(i):
        return i,j,q,{name:np.zeros(0) for name in models}
    for name,(clf,sd) in models.items():
        scores[name]=clf.decision_function((x[:,:len(sd)]/sd).clip(-8,8))
    return i,j,q,scores

def choose(i,j,q,v,valid):
    o=np.flatnonzero(valid)
    if not len(o):
        return o
    h=o[np.lexsort((-v[o],q[o]))]
    top=h[np.r_[True,np.diff(q[h])>0]]
    return top[np.argsort(-v[top],kind='stable')]

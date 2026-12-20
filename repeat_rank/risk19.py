from base19 import *
from sklearn.linear_model import LogisticRegression

def fields(d,n):
    cols='p p_pct p_z p_delta age_z price_z price_delta strength_z ratio nmiss distance_z repeat near_share higher_share'.split()
    f=source(d,['search_id','item_age_days','price','pctr']+(['target'] if d<5 else []))
    z=pd.read_parquet(f'.cache/fifteenth/market_{d}.parquet',columns=cols).to_numpy('f')
    assert np.allclose(z[:,0],f.pctr)
    return z

def design(h,m,t,raw,f):
    s,g=groups(h)
    a,b,r,e,n=[h[k].astype('i') for k in ['a','b','r','e','n']]
    idx=h['rows']
    t,raw=t[idx],raw[idx]
    v=h['value']
    old=h['old']
    new=h['recent']
    z=h['z']
    support=((a<=10).astype('i')+(b<=10)+(r<=10))
    cols=[v,old,new,z,h['v'],t,raw,(old-raw),new-t,z-new,h['v']-z,v-h['v'],a,b,r,e,
         a<=10,b<=10,r<=10,e<=10,support,abs(a-e),a-b,r-e,b-r]
    compact=np.column_stack(cols).astype('f')
    X=m[idx]
    scores=X[:,::2]
    votes=X[:,1::2]
    vote=np.column_stack([(votes<=1).mean(1),votes.std(1),votes.min(1),np.median(votes,1),
                          scores.mean(1),scores.std(1),scores.min(1),scores.max(1)])
    wide=np.column_stack([compact,vote,X,f[idx]]).astype('f')
    return wide

def fit_risk():
    h=saved(2)
    y,n,t,c,b=get(2)
    x=design(h,experts(2,n),t,b,fields(2,n))
    s,g=groups(h)
    e=h['e']
    candidates=np.flatnonzero((e>=5)&(e<=18)&(y>0))
    k=np.arange(4,18)
    pos=s[g[candidates],None]+k
    valid=k<n[g[candidates],None]
    i=np.repeat(candidates,valid.sum(1))
    j=np.lexsort((e,g))[pos[valid]]
    mask=y[i]>y[j]
    i,j=i[mask],j[mask]
    norm=(y[i].astype(float)-y[j])/ideal(y,n)[g[i]]
    hits=np.add.reduceat(((y>0)&(e<=10)).astype('i'),s)
    alone=hits[g[i]]==((e[i]<=10)&(y[i]>0)).astype('i')+((e[j]<=10)&(y[j]>0))
    models={}
    for key,w in [('gain',norm),('protect',norm*np.where(alone,1,.1)),('local',norm*np.exp(-.32*(abs(e[i]-10)+abs(e[j]-10))))]:
        for width in [12,25,33,x.shape[1]]:
            delta=x[i,:width]-x[j,:width]
            sd=delta.std(0).clip(.05)
            z=(delta/sd).clip(-5,5)
            clf=LogisticRegression(C=.003,fit_intercept=False,max_iter=200)
            clf.fit(np.r_[z,-z],np.r_[np.ones(len(z)),np.zeros(len(z))],sample_weight=np.tile(w,2))
            models[key+str(width)]=(sd,clf.coef_[0])
    return models

def candidates(h):
    s,g=groups(h)
    a,b,r,e,n=[h[k] for k in ['a','b','r','e','n']]
    u=np.flatnonzero((e>10)&((a<=10)|(b<=10)|(r<=10))&(e<=18))
    i=u.repeat(4)
    j=np.lexsort((e,g))[s[g[u],None]+np.arange(6,10)].ravel()
    return i,j,g[i]

def estimates(h,x,models):
    i,j,q=candidates(h)
    gap=x[i]-x[j]
    values={name:(gap[:,:len(sd)]/sd).clip(-5,5)@coef for name,(sd,coef) in models.items()}
    values['avg']=np.mean(list(values.values()),axis=0)
    values['blend']=.5*gap[:,1]+.3*gap[:,2]+.2*gap[:,4]
    values['vote']=gap[:,25]+.15*gap[:,29]+.25*gap[:,0]
    values['margin']=gap[:,4]+.08*gap[:,20]+.3*gap[:,1]
    return i,j,q,values

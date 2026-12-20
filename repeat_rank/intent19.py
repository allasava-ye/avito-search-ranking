from base19 import *
from scipy.optimize import minimize

def factors(d,n):
    cols='p p_pct p_z price price_z price_pct age age_pct age_z distance distance_pct strength strength_z strength_pct ratio nmiss repeat item views focus hist qlen qtokens tokens len_z loc cat high hasbudget known share'.split()
    a=pd.read_parquet(f'.cache/fifteenth/market_{d}.parquet',columns=cols)
    s=n.cumsum()-n
    g=np.arange(len(n)).repeat(n)
    v={k:a[k].to_numpy('f') for k in a}
    def avg(x):
        return np.add.reduceat(x.astype(float),s)/n
    def spread(x):
        return np.sqrt(avg((x-avg(x)[g])**2))
    def lo(x):
        return np.minimum.reduceat(x,s)
    def hi(x):
        return np.maximum.reduceat(x,s)
    def norm(x):
        return np.clip((x-avg(x)[g])/(.03+spread(x)[g]),-3,3)
    p,z,price,age,rel=v['p'],v['p_z'],v['price'],v['age'],v['strength']
    keys=g.astype('i8')*1000000000+v['loc'].astype('i8')
    _,ix,count=np.unique(keys,return_inverse=True,return_counts=True)
    loc=count[ix]/n[g]
    newest=(age==lo(age)[g])
    cheap=(price==lo(price)[g])
    best=(p==hi(p)[g])
    strongest=rel==hi(rel)[g]
    q=[n,n==35,n<20,n>=50,avg(v['high']),avg(v['known']),avg(v['share']),avg(v['hist']),avg(v['views']),
       avg(v['focus']),avg(v['hasbudget']),hi(v['repeat']),avg(v['repeat']),hi(v['item']),avg(v['qlen']),
       avg(v['qtokens']),avg(v['tokens']),avg(v['nmiss']),hi(loc),avg(loc)]
    for x in [price,age,p,rel,v['distance']]:
        q.extend([lo(x),hi(x),avg(x),spread(x),avg(x==lo(x)[g]),avg(x==hi(x)[g])])
    q.extend([avg(v['price_z']*z),avg(v['age_z']*z),avg(v['strength_z']*z),avg(v['price_z']*v['age_z']),
              avg((age<np.log(2))),avg((price==0)),hi(cheap&newest),hi(cheap&best),hi(newest&best),hi(strongest&best)])
    q=np.column_stack(q).astype('f')
    x=[z,v['p_pct'],v['price_z'],v['price_pct'],v['age_pct'],v['age_z'],v['strength_z'],v['ratio'],
       v['nmiss'],v['distance_pct'],v['repeat'],v['len_z'],loc,newest,cheap,best,strongest,
       abs(v['price_z']),abs(v['age_z']),age<np.log(2),price>avg(price)[g]+1,price+1<avg(price)[g],p>.33]
    x=np.column_stack([norm(u.astype(float)) for u in x]).astype('f')
    return x,q

def within(h):
    s,g=groups(h)
    n=h['n']
    k=np.arange(10)
    take=s[:,None]+np.minimum(n[:,None]-1,k)
    idx=np.lexsort((h['e'],g))[take]
    valid=k<n[:,None]
    return idx,valid

def fit_intent():
    h=saved(2)
    x,q=factors(2,h['n'])
    mu=q.mean(0)
    sd=q.std(0).clip(.01)
    q=np.clip((q-mu)/sd,-2.5,2.5)
    idx,valid=within(h)
    X=x[idx]
    init=np.where(valid,h['value'][idx],-1e4)
    y=h['y'][idx]*valid/ideal(h['y'],h['n'])[:,None]
    n,xsize,qsize=len(q),x.shape[1],q.shape[1]
    result={}
    for mode,c in [('edge',10000)]:
        use=valid&(np.arange(10)<5) if mode=='start' else valid
        if mode=='edge':
            use=valid&(np.arange(10)>=5)
        offset=np.where(use,init,-1e4)
        weight=y*use
        mass=weight.sum(1,keepdims=True)
        def loss(u):
            mat=u.reshape(qsize,xsize).astype('f')
            p=offset+np.einsum('nkf,nf->nk',X,q@mat)
            p-=p.max(1,keepdims=True)
            z=np.exp(p)
            denom=z.sum(1,keepdims=True)
            a=np.sum(mass*np.log(denom))-np.sum(weight*p)
            grad=q.T@np.einsum('nk,nkf->nf',(mass*z/denom-weight).astype('f'),X)
            return a+.5*c*u.dot(u),grad.ravel().astype(float)+c*u
        sol=minimize(loss,np.zeros(xsize*qsize),method='L-BFGS-B',jac=True,options=dict(maxiter=45))
        result[mode]=sol.x.reshape(qsize,xsize).astype('f')
    return mu,sd,result

def infer(x,q,models,n):
    mu,sd,mats=models
    q=np.clip((q-mu)/sd,-2.5,2.5)
    return {name:np.einsum('ij,ij->i',x,(q@mat).repeat(n,axis=0)) for name,mat in mats.items()}

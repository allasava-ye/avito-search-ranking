from data20 import *
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from metric import reference
from check16 import interval

def static(d):
    y,n,t,c,b,m=catalog(d)
    f=fields(d,n)
    x,q=factors(d,n)
    more='p age price strength near_share budget high focus last lastcat share repeat views known hist higher_share'.split()
    u=pd.read_parquet(f'.cache/fifteenth/market_{d}.parquet',columns=more)
    p=u.p.to_numpy()
    a=[t,b,m[:,::2].mean(1),m[:,::2].std(1),*m[:,::2].T,p,p>.174,f[:,2],x[:,2],x[:,5],x[:,6],x[:,9],x[:,12],
       abs(x[:,2]),u['repeat'],u.age,u.price,u.strength,u.near_share,u.budget,u.higher_share,u['last']]
    return dict(y=y,n=n,t=t,b=b,m=m,q=q,x=np.nan_to_num(np.column_stack(a).astype('f')))

def game(data,d,key='full'):
    with np.load(work/f'{d}_{key}.npz') as f:
        ix,p,v,flag=[f[k] for k in ['idx','p','v','flag']]
    n=data['n'][ix]
    s=n.cumsum()-n
    g=np.arange(len(n)).repeat(n)
    rows=np.arange(len(g))+(data['n'].cumsum()[ix]-n-s)[g]
    q=data['q'][ix]
    y=data['y'][rows]
    utility=y/np.maximum(ideal(y,n),1).repeat(n)
    w=weights[p]
    value=np.add.reduceat(w*utility[:,None],s)
    x=data['x'][rows]
    t,b=x[:,0],x[:,1]
    raw=v[:,0]-b
    new=v[:,1]-t*np.where(flag[g]==0,.4,1.)
    a=np.column_stack([v,raw,new,v[:,2]-v[:,1],v[:,3]-v[:,2],v[:,4]-v[:,3],
        abs(raw),abs(new),raw>.5,raw<-.1,abs(raw)<.01,flag[g]==0,
        x,np.log(p),1./p,(p<=10).sum(1),(p==1).sum(1)]).astype('f')
    return dict(p=p,v=v,x=a,n=n,s=s,g=g,q=q,rows=rows,y=y,u=utility,w=w,val=value,flag=flag)

def read(data,d,key='full'):
    y,n,base=data
    with np.load(work/f'{d}_{key}.npz') as f:
        ix,p,v,flag=[f[k] for k in ['idx','p','v','flag']]
    k=n[ix]
    s=k.cumsum()-k
    g=np.arange(len(k)).repeat(k)
    rows=np.arange(len(g))+(n.cumsum()[ix]-k-s)[g]
    y=y[rows]
    utility=y/np.maximum(ideal(y,k),1)[g]
    w=weights[p]
    value=np.add.reduceat(w*utility[:,None],s)
    b=base[rows]
    old=v[:,0]-b[:,1]
    new=v[:,1]-b[:,0]*np.where(flag[g]==0,.4,1.)
    a=np.column_stack([v,old,new,v[:,2]-v[:,1],v[:,3]-v[:,2],v[:,4]-v[:,3],
        abs(old),abs(new),old>.5,old<-.1,abs(old)<.01,flag[g]==0,b]).astype('f')
    return dict(p=p,v=v,x=a,n=k,s=s,g=g,rows=rows,y=y,u=utility,w=w,val=value,flag=flag)

def choose20(score,t):
    return np.where(score.max(1)>t,score.argmax(1),4)

def conflicts(h):
    p,g,s=h['p'],h['g'],h['s']
    allpairs=[]
    for j in range(4):
        r=p[:,j]
        end=p[:,4]
        for k in range(1,11):
            a=np.flatnonzero((r<=k)&(end>k))
            b=np.flatnonzero((r>k)&(end<=k))
            a=a[np.lexsort((r[a],g[a]))]
            b=b[np.lexsort((end[b],g[b]))]
            assert np.array_equal(g[a],g[b])
            allpairs.append(np.column_stack([a,b,np.full(len(a),k),np.full(len(a),j)]))
    return np.vstack(allpairs).T

def train_edge(h):
    i,j,k,m=conflicts(h)
    y=h['u'][i]-h['u'][j]
    _,ix,cnt=np.unique(i.astype('i8')*len(h['g'])+j,return_inverse=True,return_counts=True)
    mask=y!=0
    a=h['x'][:,np.r_[0:10,16:19]]
    diff=a[i[mask]]-a[j[mask]]
    sd=diff.std(0).clip(.05)
    clf=LogisticRegression(C=.001,max_iter=400)
    clf.fit((diff/sd).clip(-5,5),y[mask]>0,sample_weight=abs(y[mask])/cnt[ix[mask]])
    return sd,clf

def boundary(h,model):
    sd,clf=model
    p,g,s=h['p'],h['g'],h['s']
    x=h['x'][:,np.r_[0:10,16:19]]
    pred=[]
    for j in range(4):
        left=np.flatnonzero((p[:,j]<=10)&(p[:,4]>10))
        right=np.flatnonzero((p[:,j]>10)&(p[:,4]<=10))
        a=left[np.lexsort((p[left,j],g[left]))]
        b=right[np.lexsort((p[right,4],g[right]))]
        assert np.array_equal(g[a],g[b])
        if len(a):
            r=clf.decision_function(((x[a]-x[b])/sd).clip(-5,5))
            w=np.bincount(g[a],minlength=len(s))
            score=np.bincount(g[a],weights=r,minlength=len(s))
            pred.append(np.where(w>0,score/w.clip(1),-1e4))
        else:
            pred.append(np.full(len(s),-1e4))
    return np.column_stack(pred)

def items(h):
    x,v,p,s,g=[h[k] for k in ['x','v','p','s','g']]
    q=h['q']
    cold=h['flag'][g]==0
    z=x[:,27]
    u=x[:,28]
    peak=lambda c,w:np.exp(-.5*((z-c)/w)**2)
    cols=[cold,v[:,4]*cold,*[peak(i,.011) for i in np.arange(.03,.38,.01)]]
    clip=np.column_stack([x,*cols])
    return np.nan_to_num(clip).astype('f')

def offset(h):
    v=h['v']
    return np.clip(.55*v[:,4]+.30*v[:,1]+.15*v[:,0],-9,9).astype(float)

def fit_ridge(h):
    x=items(h)
    s,g,target=h['s'],h['g'],h['u']
    mass=np.add.reduceat(target,s)[g]
    z=offset(h)
    sd=x.std(0).clip(.05)
    a=(x/sd).astype(float)
    a-=np.add.reduceat(a,s,axis=0)[g]/h['n'][g,None]
    a=a.clip(-5,5)
    def loss(u):
        scores=z+a@u
        lse=np.log(np.add.reduceat(np.exp(scores),s))[g]
        val=target@(lse-scores)
        grad=a.T@(np.exp(scores-lse)*mass-target)
        return val+125*(u@u),grad+250*u
    sol=minimize(loss,np.zeros(len(sd)),method='L-BFGS-B',jac=True,options=dict(maxiter=45))
    return sol.x,sd

def estimate(h,ridge):
    s,g=h['s'],h['g']
    coef,sd=ridge
    a=(items(h)/sd).astype(float)
    a-=np.add.reduceat(a,s,axis=0)[g]/h['n'][g,None]
    v=offset(h)+a.clip(-5,5)@coef
    return v

def reorder(h,choice,values,alpha,scope='all',power=.45):
    s,g,n=h['s'],h['g'],h['n']
    p=h['p'][np.arange(len(g)),choice[g]].astype('i')
    use=p<=10
    if scope=='cold':
        use&=h['flag'][g]==0
    if scope=='warm':
        use&=h['flag'][g]>0
    if scope=='end':
        use&=p>=4
    if scope=='head':
        use&=p<=5
    idx=np.flatnonzero(use)
    ix=idx[np.lexsort((p[idx],g[idx]))]
    score=values[idx]*alpha-power*(1-alpha)*np.log(p[idx])
    iy=idx[np.lexsort((p[idx],-score,g[idx]))]
    z=p.copy()
    z[iy]=p[ix]
    return z

def compress(h,model):
    coef,sd=model
    s,g,n=h['s'],h['g'],h['n']
    x=items(h)
    keep=np.r_[16:44,58:x.shape[1]]
    a=(x[:,keep]/sd[keep]).astype(float)
    a-=np.add.reduceat(a,s,axis=0)[g]/n[g,None]
    return a.clip(-5,5)@coef[keep]

def dynamic(h,model,pre):
    coef,sd=model
    s,g,n,p=h['s'],h['g'],h['n'],h['p']
    cold=h['flag'][g]==0
    x=np.column_stack([h['x'][:,:16],np.log(p),1./p,(p<=10).sum(1),(p==1).sum(1),cold,h['v'][:,4]*cold]).astype('f')
    keep=np.r_[0:16,44:58]
    a=(x/sd[keep]).astype(float)
    a-=np.add.reduceat(a,s,axis=0)[g]/n[g,None]
    return offset(h)+pre[h['rows']]+a.clip(-5,5)@coef[keep]

def setup(d,model):
    data=static(d)
    h=game(data,d)
    pre=compress(h,model)
    np.testing.assert_allclose(dynamic(h,model,pre),estimate(h,model),atol=1e-8,rtol=0)
    return (data['y'],data['n'],data['x'][:,:3].copy()),pre

def fit_final():
    tr=static(3)
    model=fit_ridge(game(tr,3))
    edge=train_edge(read((tr['y'],tr['n'],tr['x'][:,:3]),3))
    return model,edge

def report(h,p):
    return np.add.reduceat(weights[p]*h['u'],h['s'])

def mean_results(h,choice,yp):
    b=h['val'][:,4]
    a=h['val'][np.arange(len(choice)),choice]
    v=report(h,yp)
    return dict(v19=b.mean(),selector=a.mean(),v20=v.mean(),gain=(v-b).mean(),ceiling=h['val'].max(1).mean(),
                switched=(choice<4).sum(),wins=(v>b+1e-10).sum(),losses=(v<b-1e-10).sum(),
                rescued=((b==0)&(v>0)).sum(),lost=((b>0)&(v==0)).sum())

def predict20(h,model,edge,pre):
    score=boundary(h,edge)
    choice=choose20(score,.5)
    v=dynamic(h,model,pre)
    y=reorder(h,choice,v,.8,'end')
    return choice,y,v

def validation():
    model,edge=fit_final()
    data,pre=setup(4,model)
    log=[]
    for seed in [0,*seeds]:
        for it in range(60 if seed else 1):
            key=f'{seed}_{it}' if seed else 'full'
            h=read(data,4,key)
            choice,p,v=predict20(h,model,edge,pre)
            rec=mean_results(h,choice,p)
            r=reorder(h,np.full(len(choice),4),v,.8,'end')
            rec.update(seed=seed,cycle=it//5,day=8+it%5,active=len(choice),total=counts[it%5] if seed else 19084,
                       order=report(h,r).mean())
            if not seed:
                print(rec,flush=True)
                np.savez(work/'hold.npz',p=p,choice=choice)
            else:
                log.append(rec)
        if seed:
            df=pd.DataFrame(log)
            df.to_csv(work/'valid.csv',index=False)
            print(seed,len(df),df.v19.mean(),df.selector.mean(),df.v20.mean(),df.ceiling.mean(),(df.gain>0).sum(),flush=True)

def evaluate_day(h,ch,p,v):
    f=source(4,['search_id','item_id','target','query'])
    s,g=h['s'],h['g']
    old=h['p'][:,4].astype(int)
    a=h['p'][np.arange(len(g)),ch[g]].astype(int)
    order=reorder(h,np.full(len(ch),4),v,.8,'end')
    assert np.array_equal(a<=10,p<=10)
    assert np.array_equal(a[a<=3],p[a<=3])
    y=h['y']
    u=h['val']
    b=u[:,4]
    z=report(h,p)
    score=reference(f[['search_id','item_id','target']].assign(score=101-p))
    np.testing.assert_array_equal(score.index,f.search_id.iloc[s])
    np.testing.assert_allclose(score.to_numpy(),z,atol=2e-15,rtol=0)
    q=f['query'].iloc[s].fillna('').str.lower().str.replace('ё','е').str.split().str.join(' ').to_numpy()
    view=pd.DataFrame(dict(search_id=f.search_id.to_numpy()[s],size=h['n'],group=h['flag'],choice=ch+15,
                           selector=report(h,a),order=report(h,order),v20=z,ceiling=u.max(1)))
    def first(r):
        return np.minimum.reduceat(np.where(y>0,r.astype(int),999),s)
    for k in range(5):
        view[f'v{k+15}']=u[:,k]
        view[f'first{k+15}']=first(h['p'][:,k])
    view['first20']=first(p)
    view['changed']=np.maximum.reduceat(weights[p]!=weights[old],s)
    view['rescued']=(b==0)&(z>0)
    view['lost']=(b>0)&(z==0)
    view.to_csv(work/'day4.csv',index=False)
    print(view.choice.value_counts(),flush=True)
    records=[]
    for name,mask in [('all',ch>=0),('switch',ch<4),('stay',ch==4),('cold',h['flag']==0),('earlier',h['flag']==1),
                      ('later',h['flag']==2),('both',h['flag']==3)]:
        lo,hi=interval((z-b)[mask],q[mask])
        r=dict(group=name,n=mask.sum(),gain=(z-b)[mask].mean(),low=lo,high=hi,win=((z>b+1e-10)&mask).sum(),
               loss=((z<b-1e-10)&mask).sum(),rescued=view.rescued[mask].sum(),lost=view.lost[mask].sum())
        for col in ['v19','selector','order','v20','ceiling']:
            r[col]=view[col][mask].mean()
        for k in [1,3,5,10]:
            r[f'old{k}']=(first(old)[mask]<=k).sum()
            r[f'new{k}']=(first(p)[mask]<=k).sum()
        records.append(r)
    df=pd.DataFrame(records)
    print(df.round(7).to_string(index=False),flush=True)
    df.to_csv(work/'segments.csv',index=False)

def produce(check=True):
    model,edge=fit_final()
    frames=[]
    results=[]
    for d in ([4] if check else [])+list(range(8,13)):
        data,pre=setup(d,model)
        h=read(data,d)
        ch,p,v=predict20(h,model,edge,pre)
        assert np.array_equal(p,ranks(-p,h['n']))
        if d==4:
            evaluate_day(h,ch,p,v)
            np.save(work/'rank4.npy',p)
        else:
            f=source(d,['search_id','item_id'])
            assert len(f)==len(p)
            f['score']=101-p
            frames.append(f)
            old=h['p'][:,4].astype(int)
            assert np.array_equal(p<=10,h['p'][np.arange(len(p)),ch[h['g']]]<=10)
            r=dict(day=d,searches=len(ch),items=len(p),changed=np.maximum.reduceat(weights[p]!=weights[old],h['s']).sum(),
                    changed_first=((p==1)&(old!=1)).sum(),switched=(ch<4).sum(),added=((p<=10)&(old>10)).sum())
            r.update({f'v{j+15}':(ch==j).sum() for j in range(5)})
            results.append(r)
            print(r,flush=True)
    pred=pd.concat(frames,ignore_index=True)
    assert len(pred)==979632 and not pred.duplicated(['search_id','item_id']).any()
    pred.to_csv(work/'choice.csv',index=False)
    pd.DataFrame(results).to_csv(work/'test_summary.csv',index=False)


if __name__=='__main__':
    check='--check' in sys.argv
    produce(check)
    if check:
        validation()

from rank20 import *
from check16 import interval
from repeat16 import block
import lightgbm as lgb

folder21=Path('.cache/twentyfirst')

def frame(data,d,key='full'):
    y,n,x=data
    h=read((y,n,x[:,:3]),d,key)
    h['a']=x[h['rows']]
    return h

def fourth(d):
    k=d if d<5 else 8
    r=np.load(folder21/f'old{k}.npy').astype('i')
    if d<5:
        return r
    n=get(8)[1]
    ix=sum(counts[:d-8])
    return r[n[:ix].sum():n[:ix+counts[d-8]].sum()]

def constants(d):
    y,n,t,c,b,m=catalog(d)
    f=pd.read_parquet(f'.cache/fifteenth/market_{d}.parquet')
    a=f['p'].to_numpy()
    cols='p p_pct p_z p_delta high age age_pct age_z price price_pct price_z distance_pct ratio strength_z strength_pct len_z repeat last item hist views known focus near_share cheap_share sim_share higher_share family_share sim_maxp near_maxp edge'.split()
    r=fourth(d)
    assert np.array_equal(r,ranks(-r,n))
    q=f[cols].to_numpy('f')
    expert=m[:,1::2]
    base=np.column_stack([t,b,m[:,::2].mean(1),r,np.log(r),r<=10,r<=5,r<=2,
                          ranks(a,n),expert.min(1),expert.max(1),expert.std(1),
                          (expert<=1).sum(1),(expert<=.5).sum(1),*m.T,q])
    return y,n,base.astype('f')

def prepare(data,d,model,key='full'):
    a,pre=data
    h=frame(a,d,key)
    _,r,v=predict20(h,*model,pre)
    h['r']=r
    h['z']=v
    return h

def environment(d,model):
    _,pre=setup(d,model[0])
    return constants(d),pre

def design21(h):
    x,r,p,z,a,s,g=[h[k] for k in ['x','r','p','z','a','s','g']]
    q=np.column_stack([z,x[:,:10],np.log(r),np.log(p).astype('f'),p.min(1),p.max(1),a[:,:14],x[:,10:16],a[:,14:]])
    return q.astype('f')

def metric21(h,r,tag):
    a=report(h,h['r'])
    b=report(h,r)
    miss=h['val'].max(1)==0
    before=h['r']
    new=(r<=10)&(before>10)
    swapped=np.maximum.reduceat(new,h['s'])
    return dict(tag=tag,ndcg=b.mean(),gain=(b-a).mean(),changes=swapped.sum(),entered=new.sum(),
                win=(b>a+1e-10).sum(),loss=(b<a-1e-10).sum(),rescued=((b>0)&(a==0)).sum(),
                common=((b>0)&miss).sum(),lost=((b==0)&(a>0)).sum(),deep=(new&(before>20)&(h['y']>0)).sum())

def holdout21():
    tr=static(3)
    h=game(tr,3)
    f=source(3,['search_id','item_id','query','target'])
    query=f['query'].iloc[h['s']].fillna('').str.lower().str.replace('ё','е').str.split().str.join(' ')
    fold=pd.util.hash_pandas_object(query,index=False).to_numpy()%4
    ids=pd.factorize(f.item_id)[0]
    out=frame(constants(3),3)
    for k in ['r','z']:
        out[k]=np.zeros(len(h['g']),'i' if k=='r' else float)
    from sanity20 import subset
    for j in range(4):
        test=fold==j
        overlap=np.bincount(ids[test[h['g']]],minlength=ids.max()+1)[ids]>0
        train=~np.maximum.reduceat(overlap,h['s'])
        a,b=subset(h,train),subset(h,test)
        model,edge=fit_ridge(a),train_edge(a)
        choice=choose20(boundary(b,edge),.5)
        z=estimate(b,model)
        out['r'][test[h['g']]]=reorder(b,choice,z,.8,'end')
        out['z'][test[h['g']]]=z
    print('holdout',report(out,out['r']).mean(),flush=True)
    return out

def subset21(h,k):
    n=h['n']
    ix=np.lexsort((h['r'],h['g']))[h['s'][:,None]+np.minimum(np.arange(k),n[:,None]-1)]
    valid=np.arange(k)<n[:,None]
    return ix,valid

def make(h):
    x=design21(h)
    r=h['r']
    a=h['a']
    v=x[:,0]
    group=h['flag'][h['g']]
    q=np.column_stack([v,h['v'],a[:,:2],np.log(a[:,3]),a[:,2],a[:,14:28:2],
                       a[:,28:33],a[:,34],a[:,37],a[:,41],a[:,42],a[:,47],a[:,48]])
    mask=(group==0)
    return np.column_stack([q,q[:,:16]*mask[:,None],q[:,:10]*(group[:,None]>=2)]).astype('f')

def fit_top(h):
    x=make(h)[:,:27]
    sd=x.std(0).clip(.05)
    ix,valid=subset21(h,15)
    w=h['u'][ix]*valid
    a=(x[ix]/sd).astype(float)
    a=(a-a.mean(1,keepdims=True)).clip(-4,4)
    u=np.where(valid,h['z'][ix],-1e4)
    mass=w.sum(1,keepdims=True)
    def loss(coef):
        z=u+a@coef
        lse=np.log(np.exp(z).sum(1,keepdims=True))
        val=np.sum(w*(lse-z))
        grad=np.einsum('ij,ijk->k',np.exp(z-lse)*mass-w,a)
        return val+125*(coef@coef),grad+250*coef
    result=minimize(loss,np.zeros(27),method='L-BFGS-B',jac=True,options=dict(maxiter=40))
    return sd,result.x

def evaluate_changes(h,r,tag):
    a=report(h,h['r'])
    b=report(h,r)
    q=h['val'].max(1)==0
    before=h['r']
    assert np.array_equal(r,ranks(-r,h['n']))
    hit=np.maximum.reduceat((r<=10)&(h['y']>0),h['s'])
    assert np.array_equal(hit,b>0)
    old=report(h,h['a'][:,3].astype(int))
    record=metric21(h,r,tag)
    record.update(v4=old.mean(),v20=a.mean(),diff4=(b-old).mean(),common_total=q.sum(),
        returned4=((b>0)&q&(old>0)).sum(),novel=((b>0)&q&(old==0)).sum(),
        top1=((r==1)&(h['y']>0)).sum(),top5=np.maximum.reduceat((r<=5)&(h['y']>0),h['s']).sum(),
        contacts=((r<=10)&(h['y']==3)).sum(),hits=hit.sum())
    return record

def table21(h,r):
    f=source(4,['search_id','item_id','target','query'])
    s,g=h['s'],h['g']
    old=h['r']
    y=h['y']
    b=report(h,r)
    a=report(h,old)
    v4=report(h,h['a'][:,3].astype(int))
    q=f['query'].iloc[s].fillna('').str.lower().str.replace('ё','е').str.split().str.join(' ').to_numpy()
    true=reference(f[['search_id','item_id','target']].assign(score=101-r))
    np.testing.assert_array_equal(true.index,f.search_id.iloc[s])
    np.testing.assert_allclose(true.to_numpy(),b,atol=2e-15,rtol=0)
    miss=h['val'].max(1)==0
    def first(p):
        return np.minimum.reduceat(np.where(y>0,p.astype('i'),999),s)
    best=first(h['p'].min(1))
    v=first(r)
    first20=first(old)
    assert np.array_equal(miss,best>10)
    incoming=(r<=10)&(old>10)
    chosen=np.minimum.reduceat(np.where(incoming&(y>0),old,999),s)
    view=pd.DataFrame(dict(search_id=f.search_id.to_numpy()[s],size=h['n'],group=h['flag'],miss=miss,best=best,
         first20=first20,first21=v,v4=v4,v20=a,v21=b,gain=b-a,returned=(a==0)&(b>0),lost=(a>0)&(b==0),
         changed=np.maximum.reduceat(incoming,s),from_rank=np.where(chosen<999,chosen,0)))
    view.to_csv(folder21/'day4.csv',index=False)
    view[miss].to_csv(folder21/'misses.csv',index=False)
    masks=dict(all=v>0,common=miss,other=~miss,near=miss&(best<=15),middle=miss&(best>15)&(best<=20),
        deep=miss&(best>20),v4hit=miss&(v4>0),v4miss=miss&(v4==0),cold=h['flag']==0,earlier=h['flag']==1,
        later=h['flag']==2,both=h['flag']==3)
    records=[]
    for name,mask in masks.items():
        lo,hi=interval((b-a)[mask],q[mask])
        w=view.loc[mask]
        records.append(dict(name=name,count=len(w),v4=w.v4.mean(),v20=w.v20.mean(),v21=w.v21.mean(),gain=w.gain.mean(),
             low=lo,high=hi,changed=w.changed.sum(),rescued=w.returned.sum(),lost=w.lost.sum(),
             wins=(w.gain>1e-10).sum(),losses=(w.gain< -1e-10).sum()))
    result=pd.DataFrame(records)
    result.to_csv(folder21/'segments.csv',index=False)
    print(result.round(7).to_string(index=False),flush=True)

def store_test(parts):
    pred=pd.concat(parts,ignore_index=True)
    assert len(pred)==979632 and not pred.duplicated(['search_id','item_id']).any()
    pred.to_csv(folder21/'choice.csv',index=False)

def prior14(d):
    k=d if d<5 else 8
    r=np.load(folder21/f'prior{k}.npy').astype('i')
    if d<5:
        return r
    n=get(8)[1]
    ix=sum(counts[:d-8])
    return r[n[:ix].sum():n[:ix+counts[d-8]].sum()]

def anchor(h,prior):
    a=h['a'].copy()
    a[:,3]=prior[h['rows']]
    assert np.array_equal(a[:,3],ranks(-a[:,3],h['n']))
    return dict(h,a=a)

def components(h,top):
    r=h['a'][:,3].astype(int)
    t=h['a'][:,0]
    b=h['a'][:,1]
    g,s,n=h['g'],h['s'],h['n']
    z=h['z']
    v=h['v']
    def convert(x):
        return x[np.lexsort((-x,g))[s[g]+r-1]]
    def center(x):
        return x-(np.add.reduceat(x,s)/n)[g]
    q=-.5*np.log(r)
    old=-.5*np.log(h['r'])
    cold=h['flag'][g]==0
    x=t*np.where(cold,.4,1)
    d=v[:,0]-b
    u=v[:,1]-x
    shift=v[:,2]-v[:,1]
    tail=v[:,4]-v[:,2]
    sd,coef=top
    feat=(make(h)[:,:27]/sd).astype(float)
    feat-=np.add.reduceat(feat,s,axis=0)[g]/n[g,None]
    corr=feat.clip(-4,4)@coef
    adjusted=z+corr
    mapped=convert(t)
    lo=mapped-t
    power=q+u+shift
    repl=.72*(adjusted+lo)+.28*old
    basis=dict(power=power,repl=repl,boost=mapped+u+shift,stable=mapped+d,fit=adjusted,
        delta=d,move=u,shift=shift,tail=tail,base=t,prior=q,mapped=mapped,old=old,
        log14=np.log1p(r),rank14=r/10,first14=r==1,top14=r<=10,first=h['r']==1,
        strong=convert(b),inv=1/r,drop=d<-.1,raise1=d>1,raw=b,
        gap=adjusted-t,obs=abs(d)>.001,agree=np.log(r/h['r']),correct=corr)
    return {k:center(v.astype(float)) for k,v in basis.items()}

def fit_best(tr):
    h=anchor(tr,prior14(3))
    top=fit_top(h)
    vals=components(h,top)
    cols=list(vals)[:13]
    x=np.column_stack([vals[k] for k in cols])
    sd=x.std(0).clip(.1)
    x=(x/sd).clip(-4,4)
    s,g=h['s'],h['g']
    y=h['u']*(h['flag'][g]>0)
    mass=np.add.reduceat(y,s)[g]
    def loss(w):
        z=vals['power']+x@w
        lse=np.log(np.add.reduceat(np.exp(z),s))[g]
        return y@(lse-z)+50*w@w,x.T@(mass*np.exp(z-lse)-y)+100*w
    w=minimize(loss,np.zeros(len(cols)),method='L-BFGS-B',jac=True,options=dict(maxiter=45)).x
    return top,cols,sd,w

def best_scores(h,prior,models):
    top,cols,sd,w=models
    vals=components(anchor(h,prior),top)
    q=h['flag'][h['g']]
    x=np.column_stack([vals[k] for k in cols])
    z=vals['power']+(x/sd).clip(-4,4)@w
    return np.choose(q.clip(0,2),[vals['prior'],vals['boost'],z])

def block21(h,d,prior,data,mask,models):
    n,g,s=h['n'],h['g'],h['s']
    _,k,_,flag,hit,x=block(data,mask)
    np.testing.assert_array_equal(k,n)
    np.testing.assert_array_equal(flag,h['flag'])
    p=prior[h['rows']]
    z=best_scores(h,prior,models)
    raw=h['a']
    v=raw[:,28]
    ref=np.zeros((len(g),x.shape[1]),'f')
    ref[hit]=x
    br=ref[:,2]
    strength=ref[:,14]
    later=ref[:,9]
    cnt=ref[:,32]
    past=ref[:,37]
    cat=raw[:,37]
    age=raw[:,34]
    def high(a):
        return np.maximum.reduceat(a,s)[g]
    def center(a,w):
        return a-(np.add.reduceat(a*w,s)/np.add.reduceat(w,s).clip(.01))[g]
    cols=[hit,br,strength,later,ref[:,5],ref[:,17],cnt,past,br-strength,later-br,br+strength,ref[:,8],
        high(br)-br,high(abs(br))-abs(br),high(strength)-strength,high(later)-later,
        v,br+v,strength+v,later+v,raw[:,8],high(v)-v,raw[:,0],p,h['r'],z,high(z)-z,h['v'][:,1]-raw[:,0]]
    for m in [br>.01,br<-.01,ref[:,6]>0,ref[:,16]>0,abs(strength)>.01]:
        cols.extend([m,np.add.reduceat(m.astype(int),s)[g],center(cat,m),center(age,m),center(v,m)])
    a=np.column_stack(cols+list(ref.T)).astype('f')
    return z,hit,a,None

def fit_rank21(tr):
    top=fit_best(tr)
    data=lookup(3)
    t=block21(tr,3,prior14(3),data,np.ones(len(data[0]),bool),top)
    return top,train_offset(tr,t)

def rank_all21(h,d,prior,data,mask,models):
    top,trees=models
    z,hit,x,_=block21(h,d,prior,data,mask,top)
    q=h['flag'][h['g']]
    warm=q>0
    v=np.zeros(len(q))
    for k in [65,316]:
        v[warm]+=.75*trees['repeat',k].predict(x[warm],raw_score=True,num_threads=2,num_iteration=20)
    return ranks(z+v,h['n']),z,v

def train_offset(h,t):
    z,hit,a,b=t
    u,s,g=h['u'],h['s'],h['g']
    mass=np.add.reduceat(u,s)[g]
    def loss(x,dataset):
        v=np.exp(z+x)
        p=v/np.add.reduceat(v,s)[g]
        return p*mass-u,(mass*p*(1-p)).clip(.0001)
    out={}
    for mode,c in [('repeat',a)]:
        l=lgb.Dataset(c,label=u,free_raw_data=False)
        for k,leaves in [(65,7),(316,15)]:
            config=dict(verbosity=-1,learning_rate=.07,num_leaves=leaves,min_data_in_leaf=90,num_threads=2,
                seed=k,lambda_l2=10,max_bin=70,feature_fraction=.73,deterministic=True,force_col_wise=True,objective=loss)
            out[mode,k]=lgb.train(config,l,num_boost_round=20)
    return out

def validate_rank(models,base):
    data=environment(4,base)
    prior=prior14(4)
    logs=[]
    study=lookup(4)
    for seed in [0,*seeds]:
        cuts=masks(study,seed,12)
        for it in range(60 if seed else 1):
            key=f'{seed}_{it}' if seed else 'full'
            h=prepare(data,4,base,key)
            cut=next(cuts) if seed else np.ones(len(study[0]),bool)
            r,z,v=rank_all21(h,4,prior,study,cut,models)
            rec=evaluate_changes(h,r,key)
            rec['plain']=report(h,ranks(z,h['n'])).mean()
            rec['later']=report(h,ranks(z+v*(h['flag'][h['g']]>1),h['n'])).mean()
            rec['oldmiss']=(h['val'].max(1)==0).mean()
            rec['v14']=report(h,prior[h['rows']]).mean()
            rec.update(seed=seed,cycle=it//5,day=it%5+8 if seed else 4,total=counts[it%5] if seed else 19084,active=len(h['n']))
            if not seed:
                print(rec,flush=True)
                table21(h,r)
                np.save(folder21/'final4.npy',r)
                pd.DataFrame([rec]).to_csv(folder21/'full.csv',index=False)
            else:
                logs.append(rec)
        if seed:
            df=pd.DataFrame(logs)
            df.to_csv(folder21/'samples.csv',index=False)
            print(seed,len(df),df.v4.mean(),df.v20.mean(),df.ndcg.mean(),(df.gain>0).sum(),flush=True)

def export_rank(models,base):
    frames=[]
    results=[]
    for d in range(8,13):
        data=environment(d,base)
        h=prepare(data,d,base)
        study=lookup(d)
        r,z,v=rank_all21(h,d,prior14(d),study,np.ones(len(study[0]),bool),models)
        assert np.array_equal(r,ranks(-r,h['n']))
        f=source(d,['search_id','item_id'])
        assert len(f)==len(r)
        f['score']=101-r
        frames.append(f)
        old=h['r']
        changed=(r<=10)&(old>10)
        cnt=np.add.reduceat(changed.astype(int),h['s'])
        rec=dict(day=d,count=len(cnt),items=len(r),changed=(cnt>0).sum(),entered=cnt.sum(),deep=(changed&(old>20)).sum(),
                 first=((r==1)&(old!=1)).sum(),order=np.maximum.reduceat(weights[r]!=weights[old],h['s']).sum())
        print(rec,flush=True)
        results.append(rec)
    store_test(frames)
    pd.DataFrame(results).to_csv(folder21/'test_summary.csv',index=False)


if __name__=='__main__':
    models=fit_rank21(holdout21())
    base=fit_final()
    if '--check' in sys.argv:
        validate_rank(models,base)
    export_rank(models,base)

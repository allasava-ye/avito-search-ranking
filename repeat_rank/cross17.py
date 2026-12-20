from base17 import *
from calibrate16 import design
from repeat16 import block
from special16 import apply
from scipy.optimize import minimize
import lightgbm as lgb

def prepare(d=2):
    x,z,n,y=design(d)
    s=n.cumsum()-n
    data=lookup(d)
    b=local(d,n)
    _,_,rule,flag,hit,F=block(data,np.ones(len(data[0]),bool))
    weight=y/ideal(y,n).repeat(n)
    mass=np.add.reduceat(weight,s).repeat(n)
    off=(np.log(mass/np.add.reduceat(np.exp(b),s).repeat(n))+b)[hit]
    q=source(d,['search_id','query','target'])['query'].iloc[s].fillna('').str.lower().str.strip()
    part=pd.util.hash_pandas_object(q,index=False).to_numpy()%6
    cols=data[3][data[2].repeat(data[0])]
    t=z.copy()
    term=np.zeros(len(y))
    for j in range(6):
        hold=(part==j).repeat(n)
        overlap=np.bincount(cols[hold],minlength=cols.max()+1)[cols]>0
        train=(~np.maximum.reduceat(overlap,s)).repeat(n)
        def loss(w):
            p=z+x@w.astype('f')
            e=np.exp(p)
            denom=np.add.reduceat(e,s).repeat(n)
            value=(weight*train)@(np.log(denom)-p)+125*(w@w)
            grad=x.T@((e*mass/denom-weight)*train).astype('f')+250*w
            return float(value),grad
        w=minimize(loss,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options=dict(maxiter=45)).x.astype('f')
        t[hold]+=.25*(x[hold]@w)
        ds=lgb.Dataset(F[train[hit]],label=weight[train&hit],init_score=off[train[hit]])
        cfg=dict(verbosity=-1,learning_rate=.07,num_leaves=9,min_data_in_leaf=140,num_threads=2,
                 seed=65,lambda_l2=5,max_bin=70,feature_fraction=.83,deterministic=True,force_col_wise=True,objective='cross_entropy')
        model=lgb.train(cfg,ds,num_boost_round=78)
        term[hit&hold]=model.predict(F[hold[hit]],raw_score=True,num_threads=2)
    c=apply(d,n,t)
    new=np.where((flag==0).repeat(n),c,t+.7*rule+.3*term)
    old=b+rule
    np.savez(folder/f'data{d}.npz',y=y,n=n,t=t,c=c,raw=b)
    np.savez_compressed(folder/f'{d}_full.npz',old=old,new=new,flag=flag,idx=np.arange(len(n)),a=ranks(old,n),b=ranks(new,n))
    print(d,evaluate(y,n,old).mean(),evaluate(y,n,new).mean())

if __name__=='__main__':
    prepare()

from combined19 import *
from repeat16 import fit as repeats

def damp(data,mask):
    c,k,act,_=link(data,mask)
    u=act.repeat(k)
    p=data[7][mask[data[1]]][u].astype(float)
    z=c['z'][u]
    q=p+z
    def smooth(x):
        return 1/(1+np.exp(-x.clip(-35,35)))
    def window(x,a,b,w):
        return smooth((x-a)/w)*smooth((b-x)/w)
    jump=window(z,.036,.07,.002)*c['high'][u]
    artifact=window(q,.266,.29,.0017)*window(p,.208,.246,.002)
    return -.4*jump*artifact

def cast(h):
    for k in ['a','b','r','e']:
        h[k]=h[k].astype('i2')
    for k in ['value','z','recent','v','old']:
        h[k]=h[k].astype('f')
    return h

def run():
    model=learn()
    models=fit()
    predictor=repeats(2)
    risk=fit_risk()
    intent=fit_intent()
    y,n,t,c,b=get(4)
    m=experts(4,n)
    price=prices(4,n)
    data=lookup(4)
    f=fields(4,n)
    x,q=factors(4,n)
    pre=infer(x,q,intent,n)['edge']
    records=[]
    for seed in [1642,47621,615882,10816,93256,271828,451902]:
        for it,mask in enumerate(masks(data,seed,12)):
            new,rows,k,rule,flag=score(data,mask,t,c,predictor)
            old=b[rows]+rule
            h=cast(baseline(model,models,data,mask,old,new,flag,k,t[rows],b[rows],m[rows],price[rows]))
            h['rows']=np.flatnonzero(rows)
            h['y']=y[rows]
            idx=h['rows']
            yy=h['y']
            base=evaluate(yy,k,-h['e'])
            pair=decide(h,m,t,b,f,risk)
            row=dict(seed=seed,cycle=it//5,day=it%5+8,total=mask.sum(),active=len(k),v18=base.mean())
            penalty=damp(data,mask)
            off=.2*pre[idx]+penalty
            s,g=groups(h)
            low=(np.add.reduceat(h['p'],s)/k)[g]<.174
            for name in ['plus','safe','full','base','low']:
                r=adjust(h,pair[name if name!='low' else 'plus'],off if name!='low' else .2*pre[idx]*low+penalty)
                v=evaluate(yy,k,-r)
                row[name]=v.mean()
                if name=='plus':
                    a,previous,lost,won=detail(h)
                    ok=(v>0)&(base==0)
                    bad=(v==0)&(base>0)
                    row.update(rescued=ok.sum(),lost=bad.sum(),old=(a&ok).sum(),prior=(previous&ok).sum(),
                               latest=(lost&ok).sum(),harm=(won&bad).sum(),cold18=base[h['f']==0].mean(),cold19=v[h['f']==0].mean())
            records.append(row)
            if it%15==14:
                df=pd.DataFrame(records)
                df.to_csv(root/'checks.csv',index=False)
                j=df[df.seed==seed]
                print(seed,it+1,j.v18.mean(),j.plus.mean(),j.safe.mean(),(j.plus>j.v18).sum(),flush=True)

if __name__=='__main__':
    run()

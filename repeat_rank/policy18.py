from pairs18 import *

def prices(d,n):
    f=source(d,['search_id','price']+(['target'] if d<5 else []))
    z=np.log1p(f.price.fillna(0).to_numpy())
    return z>(np.add.reduceat(z,n.cumsum()-n)/n).repeat(n)+1

def signal(p,high):
    peak=np.exp(-.5*((p-.115)/.009)**2)
    extra=np.exp(-.5*((p-.25)/.012)**2)
    return .14*peak+.045*extra-.06*high

def select(h,m,t,raw,models,high):
    i,j,q,dic=proposals(h,m,t,raw,models)
    n,a,b,r=[h[k] for k in ['n','a','b','r']]
    def first(val,condition,frac):
        k=choose(i,j,q,val,condition)
        return k[:int(frac*len(k))]
    core=(b[i]<=8)&(r[j]>=9)&(a[i]<=10)
    guard=first(dic['score17'],core,.25)
    keep=(b[i]>10)&(r[i]<=12)&(r[j]>=9)&((a[j]>10)|(b[j]>10))&(b[j]>=9)
    diff=.15*np.exp(-.5*((h['p']-.115)/.009)**2)-.06*high
    useful=keep&(diff[i]>=diff[j])
    supported=first(dic['hit17'],useful,.25)
    cost=first(dic['hit17'],keep&~high[i]&high[j],.1)
    def unique(k,chosen):
        return k[~np.isin(q[k],q[chosen])]
    def combine(k,l):
        return np.r_[k,unique(l,k)]
    main=combine(guard,cost)
    free=supported[~np.isin(j[supported],j[guard])]
    options={'main':main,'single':combine(guard,supported),'only':np.r_[guard,free]}
    return {key:(i[k],j[k]) for key,k in options.items()}

def change(h,pair,offset):
    n,r=h['n'],h['r'].astype('i')
    i,j=pair
    z=h['v'].astype(float)+offset
    top=r<=10
    z[i]=z[j]
    top[i]=True
    top[j]=False
    r[j]=r[i]
    return ranks(np.where(top,z,-1e4-r),n)

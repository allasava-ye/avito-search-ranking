from resolve19 import context
from risk19 import *
from intent19 import factors,fit_intent,infer,within


def decide(h,m,t,raw,f,models):
    x=design(h,m,t,raw,f)
    i,j,q,values=estimates(h,x,models)
    masks,scores=context(h,x,values,i,j,q)
    def pick(mask,score,frac):
        keys=choose(i,j,q,scores[score],masks[mask])
        return keys[:int(len(keys)*frac)]
    restore=pick('restore','odds',.3)
    older=pick('prob','robust',.1)
    prior=pick('hold','prior',.2)
    extra=pick('floor','strong',.1)
    def combine(*keys):
        k=keys[0]
        for z in keys[1:]:
            k=np.r_[k,z[~np.isin(q[z],q[k])]]
        return i[k],j[k]
    return dict(base=(i[:0],j[:0]),safe=combine(restore,older),full=combine(restore,older,prior),plus=combine(restore,older,prior,extra))

def adjust(h,pair,offset):
    n=h['n']
    e=h['e'].astype('i').copy()
    i,j=pair
    v=h['value'].astype(float)+offset
    assert len(np.unique(i))==len(i) and len(np.unique(j))==len(j)
    v[i]=v[j]
    e[i],e[j]=e[j],e[i]
    return ranks(np.where(e<=10,v,-1e4-e),n)

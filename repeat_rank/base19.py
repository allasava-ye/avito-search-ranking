from policy18 import *
from metric import discount
from rank15 import center
from thin15 import link

root=Path('.cache/nineteenth')
root.mkdir(parents=True,exist_ok=True)

def baseline(model,models,data,mask,old,new,flag,n,t,raw,m,high):
    h=assemble(model,data,mask,old,new,flag,n,t,raw,m)
    h['rows']=np.arange(n.sum())
    pair=select(h,m,t,raw,models,high)['only']
    off=signal(h['p'],high)
    h['e']=change(h,pair,off)
    h['value']=h['v']+off
    h['value'][pair[0]]=h['value'][pair[1]]
    return h

def saved(d,it=0):
    return dict(np.load(root/f'{d}_{it}.npz'))

def detail(h):
    s,g=groups(h)
    y=h['y']
    def first(p):
        return np.minimum.reduceat(np.where(y>0,p,999),s)
    u,v,w,b=[first(h[k])<=10 for k in ['a','b','r','e']]
    return u&~v&~w&~b,v&~w&~b,w&~b,b&~w


def prepare():
    y,n,t,c,b=get(2)
    m=experts(2,n)
    data=lookup(2)
    _,old,new,flag,_,_=sample(2)
    h=baseline(learn(),fit(),data,np.ones(len(data[0]),bool),old,new,flag,n,t,b,m,prices(2,n))
    h['y']=y.astype('i2')
    h['rows']=h['rows'].astype('i')
    for key in ['a','b','r','e']:
        h[key]=h[key].astype('i2')
    for key in ['value','z','recent','v','old']:
        h[key]=h[key].astype('f')
    np.savez(root/'2_0.npz',**h)

if __name__=='__main__':
    prepare()

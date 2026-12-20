from base17 import Path, np, pd, get, sample, folder, split, source, lookup, evaluate, ranks, score, ideal, masks
from method17 import shift,learn,experts,propose,swap



out=Path('.cache/eighteenth')
out.mkdir(parents=True,exist_ok=True)

def assemble(model,data,mask,old,new,flag,k,t,raw,X):
    a=ranks(old,k)
    b=ranks(new,k)
    z=new+shift(data,mask)
    i,j=propose(model,k,raw,t,X,old,z,flag,a,ranks(z,k))
    z=swap(z,i,j)
    p=data[7][mask[data[1]]&data[2][data[1]]].astype('f')
    gain=((p>=.23)&(p<.26)).astype(float)-((p>=.28)&(p<.32)).astype(float)
    scale=np.where((flag==0).repeat(k),.4,1.)
    within=z*scale+.14*gain
    pos=ranks(z,k)
    inner=z+.14*gain*np.where((flag==0).repeat(k),2.5,1.)
    rank=ranks(np.where(pos<=10,inner,-1e4-pos),k)
    return dict(a=a,b=b,r=rank,n=k,f=flag,old=old,z=z*scale,v=within,recent=new*scale,p=p)

def groups(h):
    n=h['n']
    i=n.cumsum()-n
    return i,np.arange(len(n)).repeat(n)

def stats(h):
    y,n,a,b,r=[h[k] for k in ['y','n','a','b','r']]
    u,v,w=[evaluate(y,n,-z) for z in [a,b,r]]
    return u,v,w,(u>0)&(v==0)&(w==0),(v>0)&(w==0)

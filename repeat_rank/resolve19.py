from risk19 import *

def context(h,x,values,i,j,q):
    a,b,r,e,n=[h[k] for k in ['a','b','r','e','n']]
    s,g=groups(h)
    v=h['value']
    strength=np.maximum.reduceat(v,s)[q]-v[j]
    prior=(a[i]<=10)&(b[i]>10)&(r[i]>10)
    public=(r[j]<=10)&(e[j]>=9)&(a[j]>10)&prior
    popular=(a[j]>=11)&prior&(e[j]>=8)&(r[j]<=10)
    enabled=(b[j]>=9)&public
    protect=(r[i]<=10)&(e[i]==11)&(r[j]>10)
    other=(b[i]<=10)&(r[i]>10)&(r[j]<=10)&(e[j]>=9)
    gain=h['old'][i]-h['old'][j]
    gap=h['v'][i]-h['v'][j]
    diff=h['recent'][i]-h['recent'][j]
    agree=(x[i,34:47:2]<=1).mean(1)-(x[j,34:47:2]<=1).mean(1)
    votes=(x[i,33:47:2]>x[j,33:47:2]).mean(1)
    clash=(h['f'][q]>1)
    wide=(e[i]>=13)
    scale=np.where(h['f'][q]==0,.5,1.)
    subset=dict(volatile=enabled&(strength<.9),plain=enabled&(h['f'][q]==0),repeat=enabled&(h['f'][q]>0),
                earlier=enabled&~clash,recent=enabled&clash,promote=popular&(a[i]<=8),
                certain=enabled&(agree>=0),votes=enabled&(votes>.5),prob=enabled&(h['p'][i]>=h['p'][j]),
                floor=enabled&(e[i]<=12)&(a[i]<=9),weak=enabled&(a[j]>=13),from13=public&wide,
                restore=protect,hold=other)
    scores=dict(odds=values['protect61'],prior=values['blend'],symmetric=values['gain61'],
                strong=values['avg'],margin=gap+.3*gain,majority=.3*agree+.25*votes+gain+.5*gap,
                confidence=.5*gain+.4*gap+.1*diff-.08*strength,close=gap+.04*(a[j]-a[i])-.06*strength,
                robust=np.minimum(gap+.12,gain)+.3*gain+.2*agree,choice=values['local25']+.2*votes+.1*agree)
    return subset,scores

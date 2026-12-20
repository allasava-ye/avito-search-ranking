from rank20 import *

def subset(h,mask):
    rows=mask[h['g']]
    n=h['n'][mask]
    z={key:h[key][rows] for key in ['x','p','v','w','g','u','y']}
    z.update(s=n.cumsum()-n,n=n,g=np.arange(len(n)).repeat(n),q=h['q'][mask],flag=h['flag'][mask],val=h['val'][mask])
    return z

def run():
    h=game(static(3),3)
    f=source(3,['search_id','item_id','query','target'])
    query=f['query'].iloc[h['s']].fillna('').str.lower().str.replace('ё','е').str.split().str.join(' ')
    fold=pd.util.hash_pandas_object(query,index=False).to_numpy()%4
    ids=pd.factorize(f.item_id)[0]
    records=[]
    for j in range(4):
        test=fold==j
        overlap=np.bincount(ids[test[h['g']]],minlength=ids.max()+1)[ids]>0
        train=~np.maximum.reduceat(overlap,h['s'])
        assert not (train&test).any()
        a,b=subset(h,train),subset(h,test)
        model,edge=fit_ridge(a),train_edge(a)
        choice=choose20(boundary(b,edge),.5)
        p=reorder(b,choice,estimate(b,model),.8,'end')
        rec=mean_results(b,choice,p)
        rec.update(fold=j,train=train.sum(),size=test.sum())
        records.append(rec)
        print(j,rec['gain'],flush=True)
    t=pd.DataFrame(records)
    t.to_csv(work/'sanity.csv',index=False)
    print(t.to_string(index=False),flush=True)
    print(np.average(t[['v19','selector','v20','gain']],axis=0,weights=t['size']),flush=True)
if __name__=='__main__':
    run()

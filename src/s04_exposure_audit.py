"""Post-hoc exposure audit of frozen directional forecasts; no refitting."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import average_precision_score
from s04_signed_corridors import OUT, BASE, load

meta=pd.read_csv(BASE/'stations.csv').query('core').set_index('ID').sort_index()
times,valid,state,known,onset,res,margin=load(meta)
del res,margin
edges=pd.read_csv(OUT/'directed_edges.csv').query('km<=2')
src=meta.index.get_indexer(edges.source);dst=meta.index.get_indexer(edges.target)
up=csr_matrix((np.ones(len(edges),dtype='int16'),(dst,src)),shape=(len(meta),len(meta)))
samples=np.load(OUT/'evaluation_samples.npz')
ti=times.get_indexer(pd.to_datetime(samples['forecast_time'])-pd.Timedelta(minutes=15))
ni=meta.index.get_indexer(samples['station'])
assert min(ti)>=0 and min(ni)>=0
np.testing.assert_array_equal(onset[ti+1,ni]|onset[ti+2,ni],samples['onset'])
groups=[]
for incoming in [up,up.T.tocsr()]:
    hot=np.zeros(len(ti),bool)
    for a in range(ti.min(),ti.max()+1,96):
        first,last=np.searchsorted(ti,[a,a+96]);ii=np.arange(a,min(a+96,len(times)))
        hot[first:last]=(incoming@state[ii].T.astype('int16')).T[ti[first:last]-a,ni[first:last]]>0
    groups.append(hot)
u,d=groups
assert ((~(u|d))|samples['corridor']).all()
# Keep targets with neighbors on both sides so an empty side has observable meaning.
both_degrees=(up.getnnz(axis=0)>0)&(up.getnnz(axis=1)>0)
# All current source states on either side must be known to call exposure 'only'.
missing=np.zeros(len(ti),bool)
for a in range(ti.min(),ti.max()+1,96):
    first,last=np.searchsorted(ti,[a,a+96]);ii=np.arange(a,min(a+96,len(times)))
    missing[first:last]=((up+up.T)@(~known[ii]).T.astype('int16')).T[ti[first:last]-a,ni[first:last]]>0
eligible=both_degrees[ni]&~missing
rows=[]
for name,mask in [('only_upstream',u&~d),('only_downstream',d&~u),('both',u&d),('neither',~(u|d))]:
    selected=eligible&mask;y=samples['onset'][selected]
    for family in ['boost','graphnet']:
        for graph in ['local','symmetric','forward','reverse','two_way','random_two_way']:
            for seed in ([42] if family=='boost' else [42,43]):
                pred=np.load(OUT/f'{family}_{graph}_{seed}.npy',mmap_mode='r')[selected]
                rows.append(dict(exposure=name,model=family,graph=graph,seed=seed,n=len(y),positives=y.sum(),
                                 rate=y.mean(),ap=average_precision_score(y,pred)))
result=pd.DataFrame(rows);result.to_csv(OUT/'exposure_audit.csv',index=False)
print(result.groupby('exposure')[['n','positives','rate']].first())
print(result.pivot_table(index=['model','graph'],columns='exposure',values='ap').round(4))

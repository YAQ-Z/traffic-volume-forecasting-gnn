"""District 4 core-station inventory based only on pre-evaluation information."""
import calendar
import csv
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import haversine_distances

root=Path(sys.argv[1])
out=Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root/'src'))
from s04_data import quality

def columns(path):
    with path.open() as f:
        header=next(csv.reader(f))
    assert header[0]=='Timestamp' and len(set(header))==len(header)
    return [int(c) for c in header[1:]]

annual={f.name.split('_')[1]:columns(f) for f in sorted((root/'pems04').glob('*_flow.csv'))}
print('Union:',len(set().union(*annual.values())), 'year counts:',{k:len(v) for k,v in annual.items()})
ids=annual['2023']
months=[calendar.monthrange(2023,m)[1]*96 for m in range(1,7)]
steps=sum(months)
data=root/'pems04/pems04_2023_flow.csv'
expected=pd.date_range('2023-01-01',periods=steps*3,freq='5min')
passed=np.zeros(len(ids),dtype=int)
zero_ok=passed.copy()
previous=None
offset=0
for chunk in pd.read_csv(data,dtype={str(i):'float32' for i in ids},chunksize=1152,nrows=3*steps):
    assert pd.DatetimeIndex(pd.to_datetime(chunk.pop('Timestamp'))).equals(expected[offset:offset+len(chunk)])
    x=chunk.to_numpy()
    merged=x if previous is None else np.vstack([previous,x])
    good,frozen=quality(merged)
    passed+=good[-len(x):].reshape(-1,3,len(ids)).all(1).sum(0)
    relaxed=(np.isfinite(x)&(x>=0)&~frozen[-len(x):]).reshape(-1,3,len(ids)).all(1)
    zero_ok+=relaxed.sum(0)
    previous=x[-11:].copy()
    offset+=len(x)
assert offset==3*steps
meta=pd.read_csv(root/'reports/s04_direction_audit/d04_text_meta_2022_12_13.txt',sep='\t').set_index('ID').loc[ids].copy()
meta['coverage']=passed/steps
meta['coverage_allow_zero']=zero_ok/steps
pilot=pd.read_csv(root/'results/s04_quarter_hour_8km_2023/station_selection.csv').set_index('ID')
np.testing.assert_allclose(meta.loc[pilot.index,'coverage'],pilot.train_coverage,atol=1e-12)
meta['quality_ok']=meta.coverage>=.90
meta['mappable']=meta.Latitude.between(32,43)&meta.Longitude.between(-125,-113)&meta.Dir.isin(list('NSEW'))&meta.Fwy.notna()&meta.Abs_PM.notna()
meta['core']=False
good=meta[meta.quality_ok&meta.mappable].copy()
# Keep every qualifying interchange/ramp observation. Choose mainline representatives
# within a signed route, direction and one-mile interval using training coverage.
special=good[good.Type.isin(['OR','FR','FF','HV'])]
main=good[good.Type.eq('ML')].copy()
main['mile_bin']=np.floor(main.Abs_PM)
reps=main.sort_values(['coverage','Lanes','ID'],ascending=[False,False,True]).drop_duplicates(['Fwy','Dir','mile_bin'])
meta.loc[special.index.union(reps.index),'core']=True
meta.to_csv(out/'stations.csv')
core=meta[meta.core].copy()
edges=[]
# Undirected geographic proximity along the same signed route and direction. Include
# distinct colocated facilities. Limit both straight-line and postmile separation.
for _,group in core.groupby(['Fwy','Dir']):
    xy=np.radians(group[['Latitude','Longitude']].to_numpy())
    km=6371*haversine_distances(xy)
    pm=group.Abs_PM.to_numpy()
    allowed=(km<=3)&(abs(pm[:,None]-pm[None,:])*1.609344<=3)
    np.fill_diagonal(allowed,False)
    for i,j in zip(*np.where(np.triu(allowed,1))):
        edges.append((group.index[i],group.index[j],km[i,j],abs(pm[i]-pm[j])))
edge=pd.DataFrame(edges,columns=['station_a','station_b','km','postmile_gap_mi'])
edge.to_csv(out/'candidate_edges.csv',index=False)
print(meta.groupby('Type')[['quality_ok','core']].sum().to_string())
print('Quality',meta.quality_ok.sum(),'mappable eligible',len(good),'core',len(core),'roads',core.Fwy.nunique(),'edges',len(edges),'isolates',len(set(core.index)-set(edge.station_a)-set(edge.station_b)))
print('allow-zero count',sum(meta.coverage_allow_zero>=.9),'crosscheck 8km',len(pilot))

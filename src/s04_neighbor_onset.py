"""Secondary, predefined high-flow onset evaluation of the MAE-selected model."""
import json
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import average_precision_score

from s04_full_lag_ridge import START
from s04_long_models import Dataset,DEST as PREVIOUS
from s04_weekly_messages import DEST
from s04_weekly_gnn import SEEDS


def hour_of_week(times):
    dates=pd.DatetimeIndex(times)
    return np.asarray(24*dates.dayofweek+dates.hour)


def main():
    d=Dataset()
    q=np.load(PREVIOUS/'quarterly_standardized.npy',mmap_mode='r')
    warmup=int((np.datetime64('2021-01-01T00:00')-START)/np.timedelta64(15,'m'))
    end=int((np.datetime64('2023-07-01T00:00')-START)/np.timedelta64(15,'m'))
    groups=hour_of_week(START+np.arange(warmup,end)*np.timedelta64(15,'m'))
    train=q[warmup:end]
    tau=np.empty((168,len(d.ids)),np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        for hour in range(24):
            full_hour=np.nanquantile(train[groups%24==hour],.9,axis=0)
            for weekday in range(7):
                g=24*weekday+hour
                part=train[groups==g]
                p90=np.nanquantile(part,.9,axis=0)
                tau[g]=np.where(np.isfinite(part).sum(0)>=24,p90,full_hour)
    np.save(DEST/'hour_of_week_training_p90.npy',tau)
    # Define the cohort using the same geographic neighbors for all models.
    geo=csr_matrix((np.load(DEST/'graphs.npz')['geo12']>0).astype('float32'))
    selected=json.loads((DEST/'targets.json').read_text())
    names=[selected['selected'],selected['matched_control']]
    result=[]
    cache={}
    for split in ('2024','2025'):
        ix=d.ix[split]
        times=d.times[ix]
        s=((times.astype('datetime64[m]')-START)/np.timedelta64(15,'m')).astype('int64')
        t0=tau[hour_of_week(times-np.timedelta64(15,'m'))]
        t1=tau[hour_of_week(times)]
        last=q[s-1]
        nearby=(geo@(last>t0).astype('float32').T).T>0
        at_risk=(last<=t0)&nearby&np.isfinite(t1)
        mask=d.mask[ix]
        rows,nodes=np.nonzero(mask)
        take=at_risk[mask]
        nodes=nodes[take]
        limit=t1[rows[take],nodes]
        y=((d.y[ix][mask][take]-d.mu[nodes])/d.sd[nodes])>limit
        for model in names:
            for seed in SEEDS:
                p=np.load(DEST/f'{model}_{seed}_{split}.npy',mmap_mode='r')[take]
                margin=(p-d.mu[nodes])/d.sd[nodes]-limit
                ap=average_precision_score(y,margin)
                result.append(dict(model=model,seed=seed,split=split,n=len(y),onsets=int(y.sum()),
                                   prevalence=y.mean(),AP=ap))
                cache.setdefault((model,seed),[]).append((y,margin))
    for (model,seed),parts in cache.items():
        y,p=(np.concatenate(v) for v in zip(*parts))
        result.append(dict(model=model,seed=seed,split='test',n=len(y),onsets=int(y.sum()),
                           prevalence=y.mean(),AP=average_precision_score(y,p)))
    pd.DataFrame(result).to_csv(DEST/'neighbor_onset.csv',index=False)
    print(pd.DataFrame(result).query("split=='test'").to_string(index=False))


if __name__=='__main__':
    main()

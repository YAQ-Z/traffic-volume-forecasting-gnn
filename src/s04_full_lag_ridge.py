"""A coefficient for every quarter-hour in a true 1/7/30-day contiguous history."""
import json
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.linalg.blas import ssyrk

from s04_long_panel import DEST, YEARS, quarters
from s04_long_models import Dataset, blocks
from s04_flow_forecast import metrics

H=30*96
LOOKBACK=(1,7,30)
START=np.datetime64('2020-12-01T00:00','m')


def series(d):
    final=DEST/'quarterly_standardized.npy'
    if not final.exists():
        end=np.datetime64('2026-01-01T00:00','m')
        slots=int((end-START)/np.timedelta64(15,'m'))
        temp=DEST/'quarterly_partial.npy'
        arr=np.lib.format.open_memmap(temp,mode='w+',dtype='float32',shape=(slots,len(d.ids)))
        at=0
        for year in [2020,*YEARS]:
            a=quarters(year,d.ids)
            if year==2020:
                a=a[-31*96:]
            arr[at:at+len(a)]=(a-d.mu)/d.sd
            at+=len(a)
        assert at==len(arr)
        arr.flush()
        temp.replace(final)
    return np.load(final,mmap_mode='r')


def design(d,arr,starts,ix):
    r,n=np.nonzero(d.mask[ix])
    v=np.empty((len(n),H+31),np.float32)
    at=0
    for i in ix:
        s=starts[i]
        assert s>=H
        # Past is half-open. The current target interval never enters the input.
        x=arr[s-H:s].T[d.mask[i]]
        length=len(x)
        finite=np.isfinite(x)
        target=v[at:at+length]
        target[:,:H]=np.nan_to_num(x,copy=False)
        target[:,H:H+30]=finite.reshape(length,30,96).mean(-1)
        at+=length
    assert at==len(v)
    v[:,-1]=1.
    return v,d.y[ix[r],n],n


def main():
    d=Dataset()
    arr=series(d)
    starts=((d.times.astype('datetime64[m]')-START)/np.timedelta64(15,'m')).astype('int64')
    gram=np.zeros((H+31,H+31),np.float64)
    rhs=np.zeros(H+31,np.float64)
    for ix in blocks(d.ix['train'],8):
        x,y,n=design(d,arr,starts,ix)
        if len(y):
            gram+=ssyrk(1.,x.T,lower=1)
            rhs+=x.T@((y-d.mu[n])/d.sd[n])
    gram=gram+np.tril(gram,-1).T
    coefs={}
    for days in LOOKBACK:
        k=np.r_[np.arange(H-days*96,H),np.arange(H+30-days,H+31)]
        ridge=np.eye(len(k))
        ridge[-1,-1]=0
        system=gram[np.ix_(k,k)]+ridge
        beta=solve(system,rhs[k],assume_a='pos')
        assert np.linalg.norm(system@beta-rhs[k])/np.linalg.norm(rhs[k]) < 1e-7
        np.savez(DEST/f'raw_{days}d_ridge.npz',columns=k,coefficients=beta)
        dense=np.zeros(H+31,np.float32)
        dense[k]=beta
        coefs[days]=dense
    weights=np.column_stack(list(coefs.values()))
    rows=[]
    tests={days:[] for days in LOOKBACK}
    for split in ('val','2024','2025'):
        truths=[]
        predictions=[]
        for ix in blocks(d.ix[split],8):
            v,y,n=design(d,arr,starts,ix)
            preds=np.maximum(0,(v@weights)*d.sd[n,None]+d.mu[n,None])
            assert np.isfinite(preds).all()
            truths.append(y)
            predictions.append(preds)
        ys=np.concatenate(truths)
        ps=np.concatenate(predictions)
        for col,days in enumerate(LOOKBACK):
            record=dict(model='RawRidge',mode=f'{days}d',split=split,**metrics(ys,ps[:,col]))
            print(record,flush=True)
            rows.append(record)
            if split!='val':
                tests[days].append((ys,ps[:,col]))
    for days,parts in tests.items():
        y,p=(np.concatenate(v) for v in zip(*parts))
        rows.append(dict(model='RawRidge',mode=f'{days}d',split='test',**metrics(y,p)))
    pd.DataFrame(rows).to_csv(DEST/'raw_ridge_scores.csv',index=False)


if __name__=='__main__':
    main()

"""Build causal dense and calendar-lag inputs, retaining the existing score rows."""
import json
import numpy as np
import pandas as pd
from s04_flow_panel import ROOT, OUT as PANEL, YEARS
from s04_data import quality

DEST=ROOT/'results/s04_long_history_v1'
# 96 quarter hours, three five-slot calendar windows, thirty trailing daily means.
NFEATURES=141


def quarters(year,ids,root=ROOT):
    path=root/f'pems04/pems04_{year}_flow.csv'
    columns=set(pd.read_csv(path,nrows=0))
    cols=[str(i) for i in ids if str(i) in columns]
    pos=np.flatnonzero(np.isin(ids.astype(str),cols))
    grid=pd.date_range(f'{year}-01-01',f'{year+1}-01-01',freq='5min',inclusive='left')
    result=np.full((len(grid)//3,len(ids)),np.nan,np.float32)
    tail=np.empty((0,len(cols)),np.float32)
    offset=0
    for chunk in pd.read_csv(path,usecols=['Timestamp']+cols,dtype={c:'float32' for c in cols},chunksize=1440):
        n=len(chunk)
        assert np.array_equal(pd.to_datetime(chunk.Timestamp).values,grid[offset:offset+n].values)
        raw=chunk[cols].to_numpy(dtype='float32')
        joined=np.concatenate([tail,raw])
        keep=quality(joined)[0][-n:]
        tail=joined[-11:].copy()
        result[offset//3:(offset+n)//3,pos]=np.where(keep,raw,np.nan).reshape(-1,3,len(cols)).sum(1)
        offset+=n
    assert offset==len(grid)
    return result


def main():
    DEST.mkdir(exist_ok=True)
    ids=np.load(PANEL/'station_ids.npy')
    scale=np.load(PANEL/'training_scalers.npz')
    mu,sd=scale['local_mean'],scale['local_sd']
    tail=quarters(2020,ids)[-32*96:].copy()
    for year in YEARS:
        annual=quarters(year,ids)
        values=np.concatenate([tail,annual])
        folder=PANEL/str(year)
        times=pd.DatetimeIndex(np.load(folder/'times.npy'))
        base=pd.Timestamp(year,1,1)
        starts=np.asarray((times-base)//pd.Timedelta(minutes=15))+len(tail)
        months=np.asarray(((times-pd.DateOffset(months=1))-base)//pd.Timedelta(minutes=15))+len(tail)
        target=np.load(folder/'target.npy',mmap_mode='r')
        local=np.load(folder/'local.npy',mmap_mode='r')
        assert np.array_equal(values[starts],target,equal_nan=True)
        # Integer-valued quarter flows; float64 cumulative sums avoid round-off on subtraction.
        sums=np.empty((len(values)+1,len(ids)),np.float64)
        counts=np.empty((len(values)+1,len(ids)),np.int32)
        sums[0]=0
        counts[0]=0
        np.cumsum(np.nan_to_num(values),axis=0,dtype=np.float64,out=sums[1:])
        np.cumsum(np.isfinite(values),axis=0,dtype=np.int32,out=counts[1:])
        out=np.lib.format.open_memmap(DEST/f'inputs_{year}.npy',mode='w+',dtype='float16',
                                      shape=(len(times),len(ids),NFEATURES))
        for lo in range(0,len(times),16):
            ix=slice(lo,lo+16)
            s=starts[ix,None]
            dense=s+np.arange(-96,0)
            seasonal=np.concatenate([s-96+np.arange(-2,3),s-7*96+np.arange(-2,3),
                                     months[ix,None]+np.arange(-2,3)],axis=1)
            assert (seasonal>=0).all() and (seasonal<s).all()
            ends=s+np.arange(-29,1)*96
            assert np.min(ends-96)>=0
            daily_n=counts[ends]-counts[ends-96]
            daily=np.divide(sums[ends]-sums[ends-96],daily_n,
                            out=np.full(daily_n.shape,np.nan,np.float32),where=daily_n>=72)
            fine=values[dense]
            assert np.array_equal(fine[:,-8:].transpose(0,2,1),local[ix],equal_nan=True)
            feat=np.concatenate([fine,values[seasonal],daily],axis=1).transpose(0,2,1)
            out[ix]=((feat-mu[None,:,None])/sd[None,:,None]).astype(np.float16)
        out.flush()
        tail=annual[-32*96:].copy()
        del sums,counts,out,annual,values
        print('Prepared',year,len(times),flush=True)
    (DEST/'panel.json').write_text(json.dumps(dict(features=NFEATURES,
        windows=['96 consecutive 15-minute slots','yesterday +/-2 slots','7 days ago +/-2 slots',
                 'previous calendar month +/-2 slots','30 consecutive trailing 24h means; minimum coverage 72/96'],
        aligned_with='s04_flow_forecast_v1'),indent=2))


if __name__=='__main__':
    main()

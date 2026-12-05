"""Whole-month traffic history and training-only, geography-constrained predictive edges."""
import json
import numpy as np
from s04_full_lag_ridge import START,H
from s04_long_models import Dataset,DEST as PREVIOUS,PANEL
from s04_flow_panel import ROOT

DEST=ROOT/'results/s04_weekly_messages_v1'
# First 8 columns are the current trajectory, then 8 historical pre-target and 4
# post-alignment values averaged over prior matching weekdays.
LAST=7
PRIOR_LAST=15
PRIOR_TARGET=16
ANALOG=20
DAY_LAGS=np.arange(29,0,-1)


def summaries(trajectories,mask,dist,anchor):
    logw=np.where(mask,-dist,-1e12)
    w=np.exp(logw-logw.max(1,keepdims=True))*mask
    denom=w.sum(1,keepdims=True)
    return np.where(denom>0,(w[:,:,None]*trajectories).sum(1)/np.maximum(denom,1e-10),anchor)


def make_features(d):
    q=np.load(PREVIOUS/'quarterly_by_station.npy',mmap_mode='r')
    observed=np.load(PREVIOUS/'quarterly_standardized.npy',mmap_mode='r')
    counts=np.load(PREVIOUS/'daily_observed_counts.npy',mmap_mode='r')
    starts=((d.times.astype('datetime64[m]')-START)/np.timedelta64(15,'m')).astype('int64')
    offsets=-DAY_LAGS[:,None]*96+np.arange(-8,4)
    file=DEST/'features.npy'
    if file.exists():
        return
    tmp=DEST/'features_partial.npy'
    for i,s in enumerate(starts):
        raw=q[:,s-H:s].reshape(len(d.ids),30,96)
        recent=raw[:,-1,-8:]
        hist=observed[s+offsets].transpose(2,0,1)
        mask=np.isfinite(hist).all(-1)
        hist=np.nan_to_num(hist)
        dist=np.mean((hist[:,:,:8]-recent[:,None,:])**2,axis=-1)
        week=mask&(DAY_LAGS%7==0)[None,:]
        fallback=np.concatenate([recent,np.repeat(recent[:,-1:],4,axis=-1)],axis=-1)
        weekly=summaries(hist,week,dist*0,fallback)
        sim=summaries(hist,mask,dist/.04,weekly)
        week_sim=summaries(hist,week,dist/.08,weekly)
        # Every historical quarter contributes to a three-hour profile indexed by relative weekday.
        chunks=raw.reshape(len(d.ids),30,8,12).mean(-1)
        profile=np.concatenate([chunks[:,np.arange(30,0,-1)%7==k].mean(1) for k in range(7)],axis=-1)
        per_day=np.stack([hist[:,:,7],hist[:,:,8],hist[:,:,9],hist[:,:,8]-hist[:,:,7]],axis=-1)
        feat=np.concatenate([recent,weekly,sim[:,8:9],sim,week_sim,raw[:,-1,-24:],
                             per_day.reshape(len(d.ids),-1),profile,counts[i]/np.float32(96),
                             week.sum(1,keepdims=True)/4,mask.mean(1,keepdims=True)],axis=1)
        if i==0:
            out=np.lib.format.open_memmap(tmp,mode='w+',dtype='float16',shape=(len(starts),*feat.shape))
        out[i]=feat
    out.flush()
    tmp.replace(file)


def weighted_correlations(a,b,ma,mb):
    # Rows correspond to receiving and sending stations. Pairwise complete training origins only.
    a=np.where(ma,a,0.).astype('float32')
    b=np.where(mb,b,0.).astype('float32')
    ma,mb=ma.astype('float32'),mb.astype('float32')
    n=ma.T@mb
    denom=np.maximum(n,1)
    sx=a.T@mb
    sy=ma.T@b
    cov=a.T@b-sx*sy/denom
    vx=(a*a).T@mb-sx*sx/denom
    vy=ma.T@(b*b)-sy*sy/denom
    return np.where(n>=100,cov/np.sqrt(np.maximum(vx,1e-5)*np.maximum(vy,1e-5)),0.).clip(-1,1)


def strongest(w,k):
    ranked=np.argsort(-w,axis=1,kind='stable')[:,:k]
    a=np.zeros_like(w)
    np.put_along_axis(a,ranked,np.take_along_axis(w,ranked,axis=1),axis=1)
    return np.maximum(a,a.T)


def build_graph(d):
    source=np.load(ROOT/'results/s04_core_inventory_2023/author_graph_2023.npz')
    assert np.array_equal(source['station_ids'],d.ids)
    geo=source['adjacency']
    ix=d.ix['train']
    features=np.load(DEST/'features.npy',mmap_mode='r')
    f=features[ix[0]:ix[-1]+1,:,:21].astype('float32')
    known=np.array(d.x[ix[0]:ix[-1]+1,:,142]==1)
    target=(np.nan_to_num(d.y[ix])-d.mu)/d.sd
    ok=d.mask[ix]
    local=np.stack([np.ones_like(f[:,:,LAST]),f[:,:,LAST],f[:,:,LAST]-f[:,:,LAST-1],
                    f[:,:,PRIOR_TARGET],f[:,:,PRIOR_LAST],f[:,:,ANALOG]],axis=-1).transpose(1,0,2)
    design=local*ok.T[:,:,None]
    gram=design.transpose(0,2,1)@design+np.eye(local.shape[-1])*.1
    rhs=design.transpose(0,2,1)@target.T[:,:,None]
    beta=np.linalg.solve(gram,rhs)
    error=target-(local@beta).squeeze(2).T
    # Candidate links express how a sender leads the receiver's unanticipated next-quarter flow.
    gain=f[:,:,LAST]-f[:,:,PRIOR_LAST]
    change=f[:,:,LAST]-f[:,:,LAST-1]
    lag=np.maximum(weighted_correlations(error,gain,ok,known),weighted_correlations(error,change,ok,known))
    strength=np.sqrt(geo)*np.maximum(lag,lag.T).clip(min=0)**2
    np.fill_diagonal(strength,0)
    out=dict(full=geo,geo12=strongest(geo,12),geo2=strongest(geo,2),
             learned12=strongest(strength,12),learned2=strongest(strength,2))
    for a in out.values():
        assert np.array_equal(a,a.T) and not np.any(a[geo==0])
    np.savez_compressed(DEST/'graphs.npz',station_ids=d.ids,**out)
    print({k:np.count_nonzero(a)//2 for k,a in out.items()},flush=True)


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    d=Dataset()
    make_features(d)
    build_graph(d)

"""Causal features, frozen training thresholds, and endpoint-transition metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, brier_score_loss


def calendar_groups(times, daily):
    t = pd.DatetimeIndex(times)
    return (t.day_of_week.to_numpy() if daily else (t.day_of_week.to_numpy() >= 5)*24+t.hour.to_numpy())


def fit_thresholds(values, valid, groups, train, quantile=.9, kind='relative'):
    masked=np.where(valid[train],values[train],np.nan)
    n=values.shape[1]
    g=int(groups.max())+1
    if kind=='absolute':
        return np.full((g,n),np.nanquantile(masked,quantile),dtype=np.float32)
    fallback=np.nanquantile(masked,quantile,axis=0)
    table=np.tile(fallback,(g,1))
    for k in range(g):
        part=masked[groups[train]==k]
        if len(part):
            count=np.isfinite(part).sum(0)
            q=np.nanquantile(part,quantile,axis=0)
            table[k]=np.where(count>=15,q,fallback)
    return table.astype(np.float32)


def correlation_graph(residual, train, neighbors=5):
    c=np.nan_to_num(np.corrcoef(residual[train].T),nan=0.)
    c=np.maximum(c,0)
    np.fill_diagonal(c,0)
    a=np.zeros_like(c)
    for i in range(len(c)):
        j=np.argsort(c[i])[-neighbors:]
        a[i,j]=c[i,j]
    a=np.maximum(a,a.T)
    a+=np.eye(len(a))
    a/=a.sum(1,keepdims=True)
    return a.astype(np.float32)


def features(values, valid, times, train, daily):
    """Only current/past inputs; no backward fill, no test-fitted normalization."""
    log=np.log1p(np.maximum(values,0))
    log=np.where(valid,log,np.nan)
    mean=np.nanmean(log[train],0)
    scale=np.maximum(np.nanstd(log[train],0),.1)
    z=(log-mean)/scale
    missing=~np.isfinite(z)
    # Training mean is the fallback; missingness is explicitly represented.
    z=np.nan_to_num(z,nan=0.).astype(np.float32)
    lags=[0,1,2,3,7,14,28] if daily else [0,1,2,3,6,12,24,48,168]
    parts=[]
    for lag in lags:
        a=np.zeros_like(z);m=np.ones_like(z)
        if lag==0:a[:]=z;m[:]=missing
        else:a[lag:]=z[:-lag];m[lag:]=missing[:-lag]
        parts.extend([a,m])
    t=pd.DatetimeIndex(times)
    cyc=[(t.day_of_week.to_numpy(),7),(t.day_of_year.to_numpy(),365.25)]
    if not daily:cyc.append((t.hour.to_numpy(),24))
    for a,period in cyc:
        for v in (np.sin(2*np.pi*a/period),np.cos(2*np.pi*a/period)):
            parts.append(np.broadcast_to(v[:,None],z.shape))
    parts.extend([np.broadcast_to(mean,z.shape),np.broadcast_to(scale,z.shape)])
    # Remove train-fitted usual calendar profile before graph correlations.
    groups=calendar_groups(times,daily)
    profile=np.zeros((int(groups.max())+1,z.shape[1]),np.float32)
    for g in range(len(profile)):
        idx=train[groups[train]==g]
        profile[g]=np.nanmean(log[idx],axis=0)
    residual=np.nan_to_num((log-profile[groups])/scale,nan=0.)
    return np.stack(parts,-1).astype(np.float32),mean,scale,correlation_graph(residual,train),max(lags)


def split_origins(times, start, train_end, val_end, end, horizon, lookback):
    """Forecast origins and targets both remain in their own split."""
    times=np.array(times,dtype='datetime64[ns]')
    origin=np.arange(lookback,len(times)-horizon)
    masks=[]
    for a,b in [(start,train_end),(train_end,val_end),(val_end,end)]:
        masks.append(origin[(times[origin]>=np.datetime64(a)) &
                            (times[origin+horizon]<np.datetime64(b))])
    return masks


def pick_threshold(y,p,mask):
    y=y[mask].astype(int);p=p[mask]
    candidates=np.linspace(.05,.95,19)
    scores=[f1_score(y,p>=t,zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def ap(y,p):
    return float(average_precision_score(y,p)) if np.any(y) and np.any(~y.astype(bool)) else None


def metrics(y,p,now,mask,threshold):
    pred=p>=threshold
    a=y[mask].astype(bool);b=pred[mask];s=p[mask]
    current=now[mask].astype(bool)
    # These are endpoint changes, not first-onset/lifecycle event detections.
    transition=2*current.astype(int)+a.astype(int)
    transition_pred=2*current.astype(int)+b.astype(int)
    union=((y|pred)&mask).sum(1)
    inter=((y&pred)&mask).sum(1)
    observed=mask.sum(1)>0
    iou=np.divide(inter,union,out=np.ones_like(inter,dtype=float),where=union>0)
    emerge=~current;diss=current
    return dict(n=int(mask.sum()),positive_rate=float(a.mean()),hotspot_ap=ap(a,s),
                hotspot_f1=float(f1_score(a,b,zero_division=0)),
                precision=float(precision_score(a,b,zero_division=0)),
                recall=float(recall_score(a,b,zero_division=0)),
                brier=float(brier_score_loss(a,s)),
                transition_macro_f1=float(f1_score(transition,transition_pred,labels=[0,1,2,3],average='macro',zero_division=0)),
                emergence_ap=ap(a[emerge],s[emerge]),
                dissipation_ap=ap(~a[diss],1-s[diss]),
                emergence_f1=float(f1_score(a[emerge],b[emerge],zero_division=0)),
                dissipation_f1=float(f1_score(~a[diss],~b[diss],zero_division=0)),
                emergence_n=int(emerge.sum()),dissipation_n=int(diss.sum()),
                emergence_rate=float(a[emerge].mean()) if emerge.any() else None,
                dissipation_rate=float((~a[diss]).mean()) if diss.any() else None,
                iou=float(iou[observed].mean()),threshold=float(threshold))

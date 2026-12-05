"""Strict 30-day single-station inputs for seasonal ARIMA and pooled panel ARX."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import ssyrk
from scipy.signal import lfilter

from s04_full_lag_ridge import START,H,design,series
from s04_long_models import Dataset,DEST as PREVIOUS,blocks
from s04_flow_forecast import metrics

OUT=PREVIOUS.parent/'s04_matched_month_v1'
ORDERS=(0,96,672)
LOCAL_PENALTY=100.0


def arima_kernel(theta,season,seasonal_theta):
    # Invert (1-theta*B)(1-seasonal_theta*B^season) on the finite differenced history.
    # Innovations before the first available difference in the window are set to zero.
    first=1+season
    count=H-first
    inverse=theta**np.arange(count+1,dtype='float64')
    if season:
        for j in range(season,count+1):
            inverse[j]+=seasonal_theta*inverse[j-season]
    w=np.zeros(H)
    w[-1]=1
    i=H-np.arange(1,count+1)
    w[i]-=inverse[1:]
    w[i-1]+=inverse[1:]
    if season:
        w[-season]+=1
        w[-season-1]-=1
        w[i-season]+=inverse[1:]
        w[i-season-1]-=inverse[1:]
    return w


def verify_kernel(theta,season,other,kernel):
    x=np.random.default_rng(417).normal(size=H)
    diff=np.diff(x)
    forecast=x[-1]
    denom=np.array([1.,-theta])
    if season:
        diff=diff[season:]-diff[:-season]
        seasonal=np.zeros(season+1)
        seasonal[0],seasonal[-1]=1.,-other
        denom=np.convolve(denom,seasonal)
        forecast+=x[-season]-x[-season-1]
    innovation=lfilter([1.],denom,diff)
    forecast+=denom[1:]@innovation[-(len(denom)-1):][::-1]
    assert np.allclose(x@kernel,forecast,atol=1e-9) and np.isclose(kernel.sum(),1.)


def main():
    OUT.mkdir(exist_ok=True)
    d=Dataset()
    arr=series(d)
    starts=((d.times.astype('datetime64[m]')-START)/np.timedelta64(15,'m')).astype('int64')
    candidates=[(s,a,b) for s in ORDERS for a in (.35,.65,.85,.95,.99)
                for b in ((.35,.70,.95) if s else (0.,))]
    kernels=[]
    for s,a,b in candidates:
        w=arima_kernel(a,s,b)
        verify_kernel(a,s,b,w)
        kernels.append(w)
    filters=np.ascontiguousarray(np.column_stack(kernels),dtype='float32')
    width=H+31
    n=len(d.ids)
    gram=np.zeros((width,width))
    rhs=np.zeros(width)
    # Per-station deviations in intercept and response to the latest flow change.
    cross=np.zeros((n,2,width))
    local_gram=np.zeros((n,2,2))
    local_rhs=np.zeros((n,2))
    sse=np.zeros((n,len(candidates)))
    q=np.load(PREVIOUS/'quarterly_by_station.npy',mmap_mode='r')
    counts=np.load(PREVIOUS/'daily_observed_counts.npy',mmap_mode='r')
    for split in d.ix:
        # Independently reconcile the tabular and neural archive conventions, including missing values.
        for ix in d.ix[split][::137]:
            v,y,node=design(d,arr,starts,np.array([ix]))
            s=starts[ix]
            assert np.array_equal(v[:,:H],q[node,s-H:s])
            assert np.array_equal(v[:,H:H+30],counts[ix,node].astype('float32')/96)
    print('Archive checks passed',flush=True)
    for ix in blocks(d.ix['train'],8):
        v,y,node=design(d,arr,starts,ix)
        if not len(y):
            continue
        z=(y-d.mu[node])/d.sd[node]
        gram+=ssyrk(1.,v.T,lower=1)
        rhs+=v.T@z
        p=v[:,:H]@filters
        errors=(p-z[:,None]).astype('float64')**2
        at=0
        for i in ix:
            nodes=np.flatnonzero(d.mask[i])
            sl=slice(at,at+len(nodes))
            rows=v[sl]
            diff=rows[:,H-1]-rows[:,H-2]
            cross[nodes,0]+=rows
            cross[nodes,1]+=rows*diff[:,None]
            local_gram[nodes,0,0]+=1
            local_gram[nodes,0,1]+=diff
            local_gram[nodes,1,1]+=diff.astype('float64')**2
            local_rhs[nodes,0]+=z[sl]
            local_rhs[nodes,1]+=diff*z[sl]
            sse[nodes]+=errors[sl]
            at=sl.stop
        assert at==len(y)
    print('Training sufficient statistics ready',flush=True)
    gram+=np.tril(gram,-1).T
    gram.flat[::width+1]+=1.
    gram[-1,-1]-=1.
    local_gram[:,1,0]=local_gram[:,0,1]
    local_inv=np.linalg.inv(local_gram+LOCAL_PENALTY*np.eye(2)[None])
    left=cross.reshape(n*2,width)
    correction=(local_inv@cross).reshape(n*2,width)
    system=gram-left.T@correction
    adjusted=rhs-left.T@(local_inv@local_rhs[:,:,None]).ravel()
    beta=cho_solve(cho_factor(system),adjusted)
    gamma=(local_inv@(local_rhs-(cross@beta))[:,:,None]).squeeze(-1)
    assert np.linalg.norm(system@beta-adjusted)/np.linalg.norm(adjusted)<1e-7
    fitted={}
    names={0:'ARIMA(0,1,1)',96:'SARIMA daily',672:'SARIMA weekly'}
    for s in ORDERS:
        choices=np.array([i for i,c in enumerate(candidates) if c[0]==s])
        fitted[names[s]]=choices[sse[:,choices].argmin(axis=1)]
    np.savez(OUT/'classical_weights.npz',station_ids=d.ids,arx_shared=beta,arx_local=gamma,
             candidates=np.array(candidates),**fitted)
    rows=[]
    totals={}
    ridge=np.load(PREVIOUS/'raw_30d_ridge.npz')['coefficients'].astype('float32')
    for split in ('val','2024','2025'):
        truth=[]
        preds={name:[] for name in [*fitted,'Panel ARX','Ridge']}
        for ix in blocks(d.ix[split],8):
            v,y,node=design(d,arr,starts,ix)
            arima=v[:,:H]@filters
            diff=v[:,H-1]-v[:,H-2]
            zhat={name:arima[np.arange(len(node)),choice[node]] for name,choice in fitted.items()}
            zhat['Panel ARX']=v@beta.astype('float32')+gamma[node,0]+gamma[node,1]*diff
            zhat['Ridge']=v@ridge
            for name,z in zhat.items():
                preds[name].append(np.maximum(0,z*d.sd[node]+d.mu[node]).astype('float32'))
            truth.append(y)
        truth=np.concatenate(truth)
        for name,parts in preds.items():
            p=np.concatenate(parts)
            assert np.isfinite(p).all()
            row=dict(model=name,split=split,**metrics(truth,p))
            rows.append(row)
            if split!='val':
                totals.setdefault(name,[]).append((truth,p))
        print(split,[(r['model'],round(r['mae'],3)) for r in rows if r['split']==split],flush=True)
    for name,parts in totals.items():
        y,p=(np.concatenate(a) for a in zip(*parts))
        rows.append(dict(model=name,split='test',**metrics(y,p)))
    scores=pd.DataFrame(rows)
    prior=pd.read_csv(PREVIOUS/'raw_ridge_scores.csv').query("mode=='30d'").set_index('split')
    eval_ridge=scores[scores.model=='Ridge'].set_index('split')
    assert np.allclose(eval_ridge.mae,prior.loc[eval_ridge.index].mae,atol=5e-5,rtol=0)
    for src,label in [('GNN_raw30_670_scores.csv','GNN (seed 670)'),('GNN_raw30_671_scores.csv','GNN (seed 671)'),
                      ('LSTM_raw30_670_scores.csv','LSTM'),('NodeMLP_raw30_670_scores.csv','GNN without messages')]:
        previous=pd.read_csv(PREVIOUS/src).drop(columns='mode')
        previous['model']=label
        scores=pd.concat([scores,previous],ignore_index=True)
    assert scores.groupby('split').n.nunique().eq(1).all()
    scores.to_csv(OUT/'all_matched_scores.csv',index=False)
    val=scores[(scores.split=='val')&scores.model.isin(fitted)]
    chosen=val.sort_values('mae').iloc[0].model
    (OUT/'selection.json').write_text(json.dumps(dict(chosen_arima=chosen,order_selected_on='2023 H2 validation MAE',
        parameters_selected_on='training conditional squared forecast error per station',
        history_quarters=H,arx_local_penalty=LOCAL_PENALTY),indent=2))
    print('Selected:',chosen,flush=True)


if __name__=='__main__':
    main()

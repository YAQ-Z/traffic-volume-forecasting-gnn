"""Select by average validation MAE, then audit the two improvement targets on fixed test rows."""
import json
import numpy as np
import pandas as pd

from s04_long_models import Dataset,PANEL
from s04_weekly_messages import DEST,ROOT
from s04_weekly_gnn import SEEDS
from s04_full_lag_ridge import START,H
from s04_long_models import DEST as PREVIOUS,blocks


def ridge_forecast(d,split):
    q=np.load(PREVIOUS/'quarterly_by_station.npy',mmap_mode='r')
    counts=np.load(PREVIOUS/'daily_observed_counts.npy',mmap_mode='r')
    beta=np.load(PREVIOUS/'raw_30d_ridge.npz')['coefficients'].astype('float32')
    starts=((d.times.astype('datetime64[m]')-START)/np.timedelta64(15,'m')).astype('int64')
    result=[]
    for ix in blocks(d.ix[split],8):
        for i in ix:
            ns=d.mask[i]
            x=q[ns,starts[i]-H:starts[i]]
            lev=x@beta[:H]+(counts[i,ns].astype('float32')/96)@beta[H:-1]+beta[-1]
            result.append(np.maximum(0,lev*d.sd[ns]+d.mu[ns]))
    return np.concatenate(result)


def paired_bounds(parts):
    rng=np.random.default_rng(2026)
    num,den=np.zeros(3000),np.zeros(3000)
    for daily_model,daily_ref in parts:
        days=len(daily_model)
        starts=rng.integers(days,size=(len(num),(days+6)//7))
        ix=((starts[:,:,None]+np.arange(7))%days).reshape(len(num),-1)[:,:days]
        num+=daily_model[ix].sum(1)
        den+=daily_ref[ix].sum(1)
    return np.quantile(100*(1-num/den),[.025,.975]).tolist()


def main():
    both=pd.concat([pd.read_csv(DEST/'scores.csv'),pd.read_csv(DEST/'edge_scores.csv')],ignore_index=True)
    both.to_csv(DEST/'all_scores.csv',index=False)
    ref=pd.read_csv(ROOT/'results/s04_matched_month_v1/all_matched_scores.csv')
    traditional=ref[~ref.model.str.contains('GNN')]
    best=traditional[traditional.split=='val'].sort_values('mae').iloc[0].model
    assert best=='Ridge'
    cand=both[~both.model.str.contains('none')&(both.split=='val')].groupby('model').mae.mean()
    chosen=cand.idxmin()
    control='edge_none' if chosen=='edge_predictive' else 'none'
    d=Dataset()
    f=np.load(DEST/'features.npy',mmap_mode='r')
    # Predetermined secondary question: periods already changing rapidly at issue time.
    # Use station-specific 90th percentile of the observable last-step change on training rows.
    tr=d.ix['train']
    change=np.abs(f[tr[0]:tr[-1]+1,:,7].astype('float32')-f[tr[0]:tr[-1]+1,:,6])
    threshold=np.nanquantile(np.where(d.mask[tr],change,np.nan),.90,axis=0)
    hourly={}
    metrics=[]
    weekly={key:[] for key in ('ridge','control')}
    nmonth={}
    for split in ('2024','2025'):
        index=np.load(PANEL/(split+'_index.npz'))
        y=index['observed']
        ridge=ridge_forecast(d,split)
        ridge_err=np.abs(ridge-y)
        cached=traditional[(traditional.model==best)&(traditional.split==split)].mae.item()
        assert np.isclose(cached,ridge_err.mean(dtype='float64'),atol=1e-4)
        ix=d.ix[split]
        r,n=np.nonzero(d.mask[ix])
        assert np.array_equal(y,d.y[ix[r],n]) and np.array_equal(n,index['node_index'])
        vol=np.abs(f[ix[r],n,7].astype('float32')-f[ix[r],n,6])>threshold[n]
        errors={}
        for model in (chosen,control):
            es=[]
            for seed in SEEDS:
                p=np.load(DEST/f'{model}_{seed}_{split}.npy',mmap_mode='r')
                e=np.abs(y-p)
                expected=both[(both.model==model)&(both.seed==seed)&(both.split==split)].iloc[0]
                assert len(y)==expected.n and np.isclose(e.mean(dtype='float64'),expected.mae)
                es.append(e)
            errors[model]=(es[0].astype('float64')+es[1])/2
        day=index['minute']//1440
        day-=day.min()
        for label,e in [('ridge',ridge_err),('control',errors[control])]:
            weekly[label].append((np.bincount(day,weights=errors[chosen]),np.bincount(day,weights=e)))
        for segment,mask in [('all',np.ones(len(y),bool)),('high_change',vol)]:
            for name,e in [(best,ridge_err),(control,errors[control]),(chosen,errors[chosen])]:
                metrics.append(dict(split=split,subset=segment,model=name,n=int(mask.sum()),
                                    sae=e[mask].sum(dtype='float64')))
        nmonth[split]=len(y)
    scores=pd.DataFrame(metrics)
    total=scores.groupby(['subset','model'],as_index=False)[['sae','n']].sum()
    total['split']='test'
    scores=pd.concat([scores,total],ignore_index=True)
    scores['mae']=scores.sae/scores.n
    scores.to_csv(DEST/'paired_results.csv',index=False)
    v=scores.query("split=='test' and subset=='all'").set_index('model').mae
    gain=lambda relative:100*(1-v[chosen]/v[relative])
    result=dict(selected=chosen,matched_control=control,best_classical=best,primary='MAE',
        model_gain_percent=gain(best),model_target_percent=5.,model_target_met=bool(gain(best)>5),
        graph_gain_percent=gain(control),graph_target_percent=10.,graph_target_met=bool(gain(control)>=10),
        block_bootstrap_95_percent={key:paired_bounds(p) for key,p in weekly.items()},
        average_over_individual_seed_errors=list(SEEDS),rows=nmonth,validation=cand.to_dict())
    (DEST/'targets.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    print(scores.query("split=='test'")[['subset','model','mae']].to_string(index=False))


if __name__=='__main__':
    main()

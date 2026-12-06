"""Evaluate an onset alert at the actual first high quarter on the common at-risk cohort."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import average_precision_score
from forecast_case import START, DAY, BASE

def hour_of_week(times):
    ts=pd.DatetimeIndex(times)
    return (24*ts.day_of_week+ts.hour).to_numpy()

def run(project):
    results=project/'results';week=results/'s04_weekly_messages_v1';long=results/'s04_long_history_v1';panel=results/'s04_flow_forecast_v1'
    tau=np.load(week/'hour_of_week_training_p90.npy')
    q=np.load(long/'quarterly_standardized.npy',mmap_mode='r')
    geo=csr_matrix((np.load(week/'graphs.npz')['geo12']>0).astype('float32'))
    scale=np.load(panel/'training_scalers.npz');mu,sd=scale['local_mean'],scale['local_sd']
    records=[]
    for year in ['2024','2025']:
        ts=np.load(panel/year/'times.npy');eligible=np.load(panel/year/'eligible.npy')
        slot=((ts.astype('datetime64[m]')-START)/DAY).astype(int)
        t0=tau[hour_of_week(ts-DAY)];t1=tau[hour_of_week(ts)]
        last=q[slot-1];near=(geo@(last>t0).T.astype('float32')).T>0
        take=((last<=t0)&near&np.isfinite(t1))[eligible]
        rr,nn=np.nonzero(eligible);r,n=rr[take],nn[take]
        truth=np.load(panel/year/'target.npy',mmap_mode='r')
        y=(truth[r,n]-mu[n])/sd[n]>t1[r,n]
        for model,seeds in [('predictive',[670,671]),('none',[670,671]),('LSTM',[670])]:
            for seed in seeds:
                path=long/f'LSTM_{seed}_raw30_{year}.npy' if model=='LSTM' else week/f'{model}_{seed}_{year}.npy'
                p=np.load(path,mmap_mode='r')[take]
                margin=(p-mu[n])/sd[n]-t1[r,n]
                hit=(margin>0)&y;false=(margin>0)&~y
                records.append(dict(year=year,model=model,seed=seed,at_risk=len(y),onsets=y.sum(),hits=hit.sum(),false_alerts=false.sum()))
                if model!='LSTM':
                    ref=pd.read_csv(week/'neighbor_onset.csv',dtype={'split':str})
                    row=ref[(ref.model==model)&(ref.seed==seed)&(ref.split==year)].iloc[0]
                    assert len(y)==row.n and y.sum()==row.onsets and np.isclose(average_precision_score(y,margin),row.AP)
    df=pd.DataFrame(records)
    pooled=df.groupby(['model','seed'],as_index=False)[['at_risk','onsets','hits','false_alerts']].sum()
    pooled['onset_recall']=pooled.hits/pooled.onsets
    pooled['false_positive_rate']=pooled.false_alerts/(pooled.at_risk-pooled.onsets)
    pooled['precision']=pooled.hits/(pooled.hits+pooled.false_alerts)
    pooled.to_csv(BASE/'onset_alerts.csv',index=False)
    print(pooled.to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('project',type=Path);run(p.parse_args().project)

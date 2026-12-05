"""Consolidate validation-selected forecasts and verify paired improvements on held-out rows."""
import json
import numpy as np
import pandas as pd
from s04_long_models import DEST, PANEL


def main():
    files=['ridge_scores.csv','raw_ridge_scores.csv','arx_scores.csv','tree_scores.csv',
           'GNN_670_scores.csv','GNN_671_scores.csv','LSTM_670_scores.csv',
           'GNN_raw30_670_scores.csv','GNN_raw30_671_scores.csv','LSTM_raw30_670_scores.csv',
           'NodeMLP_raw30_670_scores.csv']
    table=pd.concat([pd.read_csv(DEST/f) for f in files],ignore_index=True)
    assert not table.duplicated(['model','mode','split']).any()
    counts=json.loads((PANEL/'splits.json').read_text())
    for s in ('val','2024','2025'):
        assert (table.loc[table.split==s,'n']==counts[s]['rows']).all()
    assert (table.loc[table.split=='test','n']==counts['2024']['rows']+counts['2025']['rows']).all()
    table.to_csv(DEST/'all_scores.csv',index=False)
    summary=[]
    for model,rows in table.groupby('model'):
        val=rows[rows.split=='val'].sort_values('mae')
        chosen=val.iloc[0]['mode']
        view=rows[rows['mode']==chosen].set_index('split')
        summary.append(dict(model=model,validation_choice=chosen,validation_MAE=view.loc['val','mae'],
            MAE_2024=view.loc['2024','mae'],MAE_2025=view.loc['2025','mae'],MAE_test=view.loc['test','mae'],
            RMSE_test=view.loc['test','rmse'],WAPE_test=view.loc['test','wape']))
    summary=pd.DataFrame(summary).sort_values('MAE_test')
    summary.to_csv(DEST/'validation_selected_scores.csv',index=False)
    print(summary.round(4).to_string(index=False))
    gains={}
    for family,seed in [('GNN',670),('GNN',671),('LSTM',670)]:
        key=f'{family}_{seed}'
        chosen=summary.loc[summary.model==key,'validation_choice'].item()
        per_year=[]
        stations={}
        for s in ('2024','2025'):
            index=np.load(PANEL/(s+'_index.npz'))
            y=index['observed']
            day=index['minute']//1440
            day-=day.min()
            n=index['node_index']
            recent=np.load(DEST/f'{key}_2h_{s}.npy',mmap_mode='r')
            long=np.load(DEST/f'{key}_{chosen}_{s}.npy',mmap_mode='r')
            assert len(recent)==len(long)==len(y)
            gain=np.abs(recent-y)-np.abs(long-y)
            scores=table[(table.model==key)&(table.split==s)].set_index('mode')
            assert np.isclose(scores.loc['2h','mae']-scores.loc[chosen,'mae'],gain.mean(dtype='float64'),atol=1e-6)
            per_year.append((np.bincount(day,weights=gain),np.bincount(day)))
            stations[s]=[int((np.bincount(n,weights=gain)>0).sum()),len(np.unique(n))]
        rng=np.random.default_rng(670)
        error,count=np.zeros(3000),np.zeros(3000)
        for daily,num in per_year:
            days=len(num)
            starts=rng.integers(days,size=(len(error),(days+6)//7))
            ix=((starts[:,:,None]+np.arange(7))%days).reshape(len(error),-1)[:,:days]
            error+=daily[ix].sum(1)
            count+=num[ix].sum(1)
        gains[key]=dict(chosen=chosen,paired_MAE_gain=sum(e.sum() for e,n in per_year)/sum(n.sum() for e,n in per_year),
                        week_block_interval=np.quantile(error/count,[.025,.975]).tolist(),station_wins=stations)
    (DEST/'paired_checks.json').write_text(json.dumps(gains,indent=2))
    print(json.dumps(gains,indent=2))


if __name__=='__main__':
    main()

"""Verify common scoring rows and compare the graph against its two matched controls."""
import hashlib
import json

import numpy as np
import pandas as pd

from s04_flow_panel import OUT
from s04_flow_forecast import SEED, MODELS, metrics


def main():
    ids = np.load(OUT/'station_ids.npy')
    manifest = json.loads((OUT/'splits.json').read_text())
    scores = pd.concat([pd.read_csv(OUT/'scores.csv'),pd.read_csv(OUT/'graph_control_scores.csv')])
    names = MODELS + ['ShuffledGraphLSTM']
    assert len(scores) == len(names)*4 and not scores.duplicated(['model','split']).any()
    scores.to_csv(OUT/'all_scores.csv',index=False)
    station_errors = []
    daily = {name:[] for name in ('LSTM','ShuffledGraphLSTM')}
    for split in ('2024','2025'):
        idx = np.load(OUT/(split+'_index.npz'))
        y,minute,node = (idx[key] for key in ('observed','minute','node_index'))
        digest = hashlib.sha256(minute.tobytes()+node.tobytes()).hexdigest()
        assert digest==manifest[split]['row_sha256']
        count = np.bincount(node,minlength=len(ids))
        frame=pd.DataFrame(dict(year=int(split),station_id=ids,n=count))
        graph = np.load(OUT/('GraphLSTM_'+split+'.npy'))
        day = minute//1440
        day -= day.min()
        for name in names:
            p = np.load(OUT/(name+'_'+split+'.npy'))
            assert len(p)==len(y) and np.isfinite(p).all()
            score=metrics(y,p)
            cached=scores[(scores.model==name)&(scores.split==split)].iloc[0]
            for k in score:
                assert np.isclose(score[k],cached[k],rtol=1e-9)
            err=np.abs(p-y)
            sums=np.bincount(node,weights=err,minlength=len(ids))
            frame[name+'_mae']=np.divide(sums,count,out=np.full_like(sums,np.nan),where=count>0)
            if name in daily:
                daily[name].append((np.bincount(day,weights=err-np.abs(graph-y)),np.bincount(day)))
        folder=OUT/split
        eligible=np.load(folder/'eligible.npy',mmap_mode='r')
        a=np.load(folder/'neighbor.npy',mmap_mode='r')[:,:,-1]
        b=np.load(folder/'shuffled_neighbor.npy',mmap_mode='r')[:,:,-1]
        corrs=np.full(len(ids),np.nan)
        for j in range(len(ids)):
            good=eligible[:,j] & np.isfinite(a[:,j]) & np.isfinite(b[:,j])
            if good.sum()>=30 and a[good,j].std()>0 and b[good,j].std()>0:
                corrs[j]=np.corrcoef(a[good,j],b[good,j])[0,1]
        frame['real_shuffled_neighbor_correlation']=corrs
        print(split,'median correlation of true versus shuffled neighbor history',np.nanmedian(corrs))
        station_errors.append(frame)
    pd.concat(station_errors).to_csv(OUT/'station_errors.csv',index=False)
    results = {}
    for name,parts in daily.items():
        rng = np.random.default_rng(SEED)
        draws = []
        for _ in range(3000):
            sums,count=0.,0
            for err,n in parts:
                days=len(n)
                starts=rng.integers(days,size=(days+6)//7)
                ix=((starts[:,None]+np.arange(7))%days).ravel()[:days]
                sums+=err[ix].sum()
                count+=n[ix].sum()
            draws.append(sums/count)
        results[name]=dict(mae_reduction=sum(e.sum() for e,n in parts)/sum(n.sum() for e,n in parts),
                           ci95=np.quantile(draws,[.025,.975]).tolist())
    (OUT/'graph_comparisons.json').write_text(json.dumps(results,indent=2))
    print(scores.loc[scores.split=='test'].to_string(index=False))
    print(json.dumps(results,indent=2))
    for frame in station_errors:
        print(int(frame.year.iloc[0]),'scorable nodes',int((frame.n>0).sum()),'favor graph over LSTM',
              int((frame.GraphLSTM_mae<frame.LSTM_mae).sum()),'over shuffled',
              int((frame.GraphLSTM_mae<frame.ShuffledGraphLSTM_mae).sum()))


if __name__=='__main__':
    main()

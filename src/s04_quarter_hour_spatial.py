"""Paired boosting ablation for the 15-minute S04 comparison."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from s04_core import choose_cutoff,scores
from s04_quarter_hour import OUT, load_series, build


def spatial_features(x, indices, edges, prior):
    # Summarize current residual, threshold margin, and state only where known.
    batches=[]
    weights=prior/prior.sum(1,keepdims=True)
    for offset in range(0,len(indices),64):
        a=x[indices[offset:offset+64]]
        values=a[:,:,:4]  # residual, margin, validity, hotspot state
        mask=np.stack([values[:,:,2],values[:,:,2],a[:,:,4]],axis=-1)
        observed=values[:,:,[0,1,3]]*mask
        den=mask.sum(1,keepdims=True)-mask
        reg=(observed.sum(1,keepdims=True)-observed)/np.maximum(den,1)
        weight=weights[None,:,:,None]
        den_local=(mask[:,edges]*weight).sum(2)
        loc=(observed[:,edges]*weight).sum(2)/np.maximum(den_local,1e-8)
        batches.append(np.concatenate([reg,loc],axis=-1))
    return np.concatenate(batches)


def main():
    start,flow,meta=load_series()
    x,y,mask,near,edges,prior,splits=build(start,flow,meta)
    train=np.sort(np.random.default_rng(2023).choice(splits['train'],2400,replace=False))
    val,test=splits['validation'],splits['evaluation']
    spatial={k:spatial_features(x,ii,edges,prior) for k,ii in [('train',train),('val',val),('test',test)]}
    rows=[]
    for name,dim in [('boost_region',3),('boost_region_graph',6)]:
        pv=np.empty(y[val].shape,dtype='float32');pt=np.empty(y[test].shape,dtype='float32')
        for h in range(2):
            ti,ni=np.nonzero(mask[train,:,h])
            j=np.random.default_rng(42+h).choice(len(ti),min(len(ti),100000),replace=False)
            ti,ni=ti[j],ni[j]
            inputs=np.concatenate([x[train[ti],ni],spatial['train'][ti,ni,:dim]],axis=-1)
            model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,early_stopping=False,random_state=42)
            model.fit(inputs,y[train[ti],ni,h])
            for key,idx,dest in [('val',val,pv),('test',test,pt)]:
                for first in range(0,len(idx),128):
                    sl=slice(first,first+128)
                    v=np.concatenate([x[idx[sl]],spatial[key][sl,:,:dim]],axis=-1)
                    dest[sl,:,h]=model.predict_proba(v.reshape(-1,v.shape[-1]))[:,1].reshape(v.shape[:2])
        np.savez_compressed(OUT/f'{name}_42_forecast.npz',prob=pt.astype('float16'))
        for task,h in [('state',0),('onset',1),('corridor',1)]:
            mv,mt=mask[val,:,h].copy(),mask[test,:,h].copy()
            if task=='corridor':
                mv &= near[val]; mt &= near[test]
            cutoff=choose_cutoff(y[val,:,h],pv[:,:,h],mv)
            rows.append(dict(model=name,seed=42,task=task,**scores(y[test,:,h],pt[:,:,h],mt,cutoff)))
        print(name,[round(r['ap'],4) for r in rows[-3:]],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'spatial_boosting_metrics.csv',index=False)


if __name__=='__main__':
    main()

"""Direction-of-travel ablation on frozen 2023 core station IDs."""
from pathlib import Path
import copy
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
import torch
from torch import nn
from s04_data import ROOT, quality, distances
from s04_core import event_states, choose_cutoff
from s04_event_audit import smooth_calendar_threshold

BASE=ROOT/'results/s04_core_inventory_2023'
OUT=ROOT/'results/s04_signed_corridors_v1'
REVERSE_ROUTES={71,153,282,580,780}


def graph(meta):
    audit=[]
    for e in pd.read_csv(BASE/'candidate_edges.csv').itertuples():
        a,b=meta.loc[e.station_a],meta.loc[e.station_b]
        assert a.Fwy==b.Fwy and a.Dir==b.Dir
        increasing=(a.Dir in ['N','E']) != (a.Fwy in REVERSE_ROUTES)
        src,dst=(a,b) if (a.Abs_PM<b.Abs_PM)==increasing else (b,a)
        reason='accepted'
        if a.Abs_PM==b.Abs_PM: reason='equal_mile'
        elif (src.Type,dst.Type) not in [('ML','ML'),('OR','ML'),('ML','FR')]:
            reason='unverified_facility_connection'
        audit.append(dict(a=e.station_a,b=e.station_b,reason=reason,route=a.Fwy,dir=a.Dir,
                          source=int(src.name) if reason=='accepted' else None,
                          target=int(dst.name) if reason=='accepted' else None,
                          source_type=src.Type,target_type=dst.Type,
                          source_mile=src.Abs_PM,target_mile=dst.Abs_PM,km=e.km))
    audit=pd.DataFrame(audit)
    audit.to_csv(OUT/'edge_audit.csv',index=False)
    edges=audit[audit.reason.eq('accepted')].copy()
    edges[['source','target']]=edges[['source','target']].astype(int)
    edges.to_csv(OUT/'directed_edges.csv',index=False)
    source,target=(meta.index.get_indexer(edges[c]) for c in ['source','target'])
    weights=np.exp(-edges.km.to_numpy()/2).astype('float32')
    size=(len(meta),)*2
    up=csr_matrix((weights,(target,source)),shape=size)
    down=up.T.tocsr()
    swap=np.random.default_rng(991).random(len(weights))<.5
    random=csr_matrix((weights,(np.where(swap,source,target),np.where(swap,target,source))),shape=size)
    assert not (up.multiply(down)).nnz and (up+down-random-random.T).count_nonzero()==0
    print('EDGES',audit.reason.value_counts().to_dict(), 'incident nodes',len(set(source)|set(target)),flush=True)
    return [up+down,up,down,random,random.T.tocsr()]


def load(meta):
    ids=meta.index.astype(str).tolist()
    starts=pd.date_range('2023-01-01','2024-01-01',freq='15min',inclusive='left')
    flow=np.empty((len(starts),len(ids)),dtype='float32')
    offset=0; tail=None
    for c in pd.read_csv(ROOT/'pems04/pems04_2023_flow.csv',usecols=ids+['Timestamp'],chunksize=1152,
                         dtype={i:'float32' for i in ids}):
        times=pd.DatetimeIndex(pd.to_datetime(c.pop('Timestamp')))
        assert times.equals(pd.date_range(starts[offset],periods=len(c),freq='5min'))
        v=c[ids].to_numpy(); merged=v if tail is None else np.vstack([tail,v])
        ok=quality(merged)[0][-len(v):].reshape(-1,3,len(ids)).all(1)
        vals=v.reshape(-1,3,len(ids)).sum(1)
        flow[offset:offset+len(vals)]=np.where(ok,vals,np.nan)
        tail=v[-11:].copy();offset+=len(vals)
    assert offset==len(starts)
    cut=starts<'2023-07-01'
    np.testing.assert_allclose(np.isfinite(flow[cut]).mean(0),meta.coverage,atol=1e-12)
    mid=starts+pd.Timedelta(minutes=7.5)
    group=((mid.day_of_week>=5)*24+mid.hour).to_numpy()
    valid=np.isfinite(flow);state=np.zeros_like(valid);known=state.copy();onset=state.copy()
    residual=np.empty_like(flow);margin=np.empty_like(flow)
    for left in range(0,len(ids),64):
        sl=slice(left,left+64);v=np.log1p(flow[:,sl])
        refs=np.stack([np.nanquantile(v[cut&(group==g)],[.5,.75,.90],axis=0) for g in range(48)])
        assert np.isfinite(refs).all()
        median,low,high=[smooth_calendar_threshold(refs[:,k],mid) for k in range(3)]
        scale=np.maximum(np.nanstd(v[cut],axis=0),.1)
        residual[:,sl]=np.nan_to_num((v-median)/scale)
        margin[:,sl]=np.nan_to_num((v-high)/scale)
        state[:,sl],known[:,sl],onset[:,sl],_=event_states(v>high,v<=low,valid[:,sl],entry=1,exit_steps=1)
    return starts,valid,state,known,onset,residual,margin


def sample_arrays(meta,graphs):
    times,valid,state,known,onset,res,margin=load(meta)
    dist=distances(meta[['Latitude','Longitude']])
    corridor=csr_matrix(((dist<=2)&~np.eye(len(meta),dtype=bool)&
        (meta.Fwy.to_numpy()[:,None]==meta.Fwy.to_numpy())&
        (meta.Dir.to_numpy()[:,None]==meta.Dir.to_numpy())).astype('float32'))
    datasets=[]
    for seed,(name,a,b,budget) in enumerate([('train','2023-01-01','2023-07-01',200000),
             ('validation','2023-07-01','2023-09-01',100000),('evaluation','2023-09-01','2024-01-01',400000)]):
        # Uniform eligible station-times without replacement via oversampled rejection.
        rng=np.random.default_rng(420+seed)
        possible=np.arange(672,len(times)-2)
        origins=possible[(times[possible]>=a)&(times[possible+2]<b)]
        candidates=rng.choice(len(origins)*len(meta),size=min(3*budget,len(origins)*len(meta)),replace=False)
        ts,ns=origins[candidates//len(meta)],candidates%len(meta)
        eligible=known[ts,ns]&~state[ts,ns]&valid[ts,ns]&valid[ts+1,ns]&valid[ts+2,ns]
        ts,ns=ts[eligible][:budget],ns[eligible][:budget]
        assert len(ts)==budget
        order=np.argsort(ts);ts,ns=ts[order],ns[order]
        own=[res[ts,ns],margin[ts,ns]]
        for lag in (1,2,3,4,6,8,96,672):
            own.extend([res[ts-lag,ns],valid[ts-lag,ns]])
        for phase in [(times[ts].hour+times[ts].minute/60+.125)/24,times[ts].day_of_week/7]:
            own.extend([np.sin(2*np.pi*phase),np.cos(2*np.pi*phase)])
        local=np.stack(own,axis=1).astype('float32')
        # Each relation aggregates only available source measurements at t and t-1.
        relation=[np.empty((len(ts),6),'float32') for _ in graphs]
        near=np.empty(len(ts),bool)
        for left in range(ts.min(),ts.max()+1,96):
            right=min(left+96,len(times));first,last=np.searchsorted(ts,[left,right])
            if first==last:continue
            ii=np.arange(left,right); rr=ts[first:last]-left;cc=ns[first:last]
            near[first:last]=((corridor@state[ii].T.astype('float32')).T[rr,cc]>0)
            for j,g in enumerate(graphs):
                for k,(v,observed) in enumerate([(res,valid),(state,known),(margin,valid)]):
                    for lag in (0,1):
                        obs=observed[ii-lag].T.astype('float32')
                        den=g@obs; num=g@(v[ii-lag].T*obs)
                        avg=np.divide(num,den,out=np.zeros_like(num),where=den>0)
                        relation[j][first:last,2*k+lag]=avg.T[rr,cc]
        y=onset[ts+1,ns]|onset[ts+2,ns]
        np.savez_compressed(OUT/f'{name}_samples.npz',station=meta.index.to_numpy()[ns],
                            forecast_time=(times[ts]+pd.Timedelta(minutes=15)).to_numpy(),onset=y,corridor=near)
        datasets.append((local,relation,y,near,ts))
    return datasets


def design(dataset,kind):
    local,graphs=dataset[:2]; zero=np.zeros_like(graphs[0])
    branches={'local':(zero,zero),'symmetric':(graphs[0],graphs[0]),'forward':(graphs[1],graphs[1]),
              'reverse':(graphs[2],graphs[2]),'two_way':(graphs[1],graphs[2]),'random_two_way':(graphs[3],graphs[4])}
    return np.column_stack((local,*branches[kind]))


def main():
    OUT.mkdir(exist_ok=False)
    meta=pd.read_csv(BASE/'stations.csv').query('core').set_index('ID').sort_index()
    assert len(meta)==1256
    graphs=graph(meta)
    data=sample_arrays(meta,graphs);torch.set_num_threads(2)
    yt,yv,ye=[d[2] for d in data];near=data[2][3]
    print('Samples',[(len(d[2]),int(d[2].sum()),int(d[3].sum())) for d in data],flush=True)
    rows=[];weeks=[]
    for kind in ['local','symmetric','forward','reverse','two_way','random_two_way']:
        train,val,test=[design(d,kind) for d in data]
        for method,seed in [('boost',42),('graphnet',42),('graphnet',43)]:
            if method=='boost':
                m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.1,early_stopping=False,random_state=seed)
                m.fit(train,yt);pv=m.predict_proba(val)[:,1];pt=m.predict_proba(test)[:,1]
            else:
                torch.manual_seed(seed);rng=np.random.default_rng(seed)
                # One graph convolution: independent linear projections of local and each
                # normalized neighbor message are equivalent to this concatenated linear layer.
                m=nn.Sequential(nn.Linear(train.shape[1],48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,1))
                opt=torch.optim.AdamW(m.parameters(),lr=.002);best=np.inf
                for epoch in range(20):
                    for batch in np.array_split(rng.permutation(len(yt)),128):
                        logits=m(torch.from_numpy(train[batch])).flatten()
                        loss=nn.functional.binary_cross_entropy_with_logits(logits,torch.from_numpy(yt[batch].astype('float32')))
                        opt.zero_grad();loss.backward();opt.step()
                    with torch.no_grad():
                        logits=m(torch.from_numpy(val)).flatten()
                        score=nn.functional.binary_cross_entropy_with_logits(logits,torch.from_numpy(yv.astype('float32'))).item()
                    if score<best:best=score;weights=copy.deepcopy(m.state_dict())
                m.load_state_dict(weights)
                with torch.no_grad():
                    pv=m(torch.from_numpy(val)).sigmoid().numpy().ravel()
                    pt=m(torch.from_numpy(test)).sigmoid().numpy().ravel()
            np.save(OUT/f'{method}_{kind}_{seed}.npy',pt.astype('float32'))
            for task,vsel,sel in [('onset',np.ones(len(yv),bool),np.ones(len(ye),bool)),('corridor',data[1][3],near)]:
                cut=choose_cutoff(yv,pv,vsel)
                precision,recall,f1,_=precision_recall_fscore_support(ye[sel],pt[sel]>=cut,average='binary',zero_division=0)
                rows.append(dict(model=method,graph=kind,seed=seed,task=task,ap=average_precision_score(ye[sel],pt[sel]),
                                 precision=precision,recall=recall,f1=f1,cutoff=cut,n=int(sel.sum()),positives=int(ye[sel].sum())))
                for week in np.unique(data[2][4]//672):
                    ii=sel&(data[2][4]//672==week)
                    if ye[ii].any():weeks.append(dict(model=method,graph=kind,seed=seed,task=task,week=week,ap=average_precision_score(ye[ii],pt[ii])))
            pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(weeks).to_csv(OUT/'weeks.csv',index=False)
            print(method,kind,seed,round(rows[-2]['ap'],4),round(rows[-1]['ap'],4),flush=True)

if __name__=='__main__':main()

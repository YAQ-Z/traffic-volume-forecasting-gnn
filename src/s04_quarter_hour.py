"""S04 fifteen-minute, 8 km San Jose comparison. Run from the project src directory."""
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from s04_data import ROOT, distances, quality
from s04_core import event_states, pair_correlation, choose_cutoff, scores
from s04_event_audit import smooth_calendar_threshold

OUT = ROOT / 'results/s04_quarter_hour_8km_2023'
META = ROOT / 'reports/s04_direction_audit/d04_text_meta_2022_12_13.txt'
SPLITS = [('train','2023-01-01','2023-07-01'), ('validation','2023-07-01','2023-09-01'),
          ('evaluation','2023-09-01','2024-01-01')]


def load_series():
    meta = pd.read_csv(META, sep='\t').set_index('ID').sort_index()
    meta['km'] = distances(meta[['Latitude','Longitude']], [[37.36,-121.90]])[:,0]
    meta = meta.loc[meta.km <= 8].copy()
    ids = meta.index.astype(str).tolist()
    path = ROOT/'pems04/pems04_2023_flow.csv'
    frame = pd.read_csv(path, usecols=['Timestamp']+ids, dtype={s:'float32' for s in ids}).set_index('Timestamp')
    frame.index = pd.to_datetime(frame.index)
    expected = pd.date_range('2023-01-01', '2024-01-01', freq='5min', inclusive='left')
    assert frame.index.is_unique
    values = frame.reindex(expected)[ids].to_numpy()
    valid = quality(values)[0].reshape(-1,3,len(ids)).all(axis=1)
    summed = values.reshape(-1,3,len(ids)).sum(axis=1)
    start = expected[::3]
    meta['train_coverage'] = valid[start<'2023-07-01'].mean(0)
    keep = meta.train_coverage >= .90
    meta.to_csv(OUT/'station_selection.csv')
    return start, np.where(valid[:,keep], summed[:,keep], np.nan), meta[keep]


def build(start, flow, meta):
    train = start < '2023-07-01'
    mid = start + pd.Timedelta(minutes=7.5)
    group = ((mid.day_of_week>=5)*24+mid.hour).to_numpy()
    log = np.log1p(flow)
    refs = np.stack([np.nanquantile(log[train & (group==g)],[.5,.75,.9],axis=0) for g in range(48)])
    assert np.isfinite(refs).all()
    med,lo,hi = [smooth_calendar_threshold(refs[:,j],mid).astype('float32') for j in range(3)]
    valid = np.isfinite(log)
    state,known,onset,_ = event_states(log>hi,log<=lo,valid,entry=1,exit_steps=1)
    scale = np.maximum(np.nanstd(log[train],axis=0),.1)
    residual = np.nan_to_num((log-med)/scale)
    inner = distances(meta[['Latitude','Longitude']])
    corridor = ((inner<=2) & (meta.Fwy.to_numpy()[:,None]==meta.Fwy.to_numpy()[None,:])
                & (meta.Dir.to_numpy()[:,None]==meta.Dir.to_numpy()[None,:]))
    np.fill_diagonal(corridor,False)
    corr = pair_correlation(residual[train],residual[train],valid[train],valid[train])
    weights = np.exp(-inner/2)*(.25+.75*np.maximum(corr,0))
    np.fill_diagonal(weights,0)
    edges = np.argsort(weights,axis=1)[:,-8:]
    prior = np.take_along_axis(weights,edges,axis=1)
    info = [residual, np.nan_to_num((log-hi)/scale),valid,state,known]
    for lag in [1,2,3,4,6,8,96,672]:
        info.extend([np.roll(residual,lag,axis=0),np.roll(valid,lag,axis=0)])
    for phase in [(mid.hour+mid.minute/60)/24,mid.day_of_week/7]:
        for wave in [np.sin,np.cos]:
            info.append(np.broadcast_to(wave(2*np.pi*phase.to_numpy())[:,None],log.shape))
    x = np.stack(info,axis=-1).astype('float32')
    y = np.stack([np.roll(state,-2,axis=0),np.roll(onset,-1,axis=0)|np.roll(onset,-2,axis=0)],axis=-1)
    ok = known & valid & np.roll(valid,-1,axis=0) & np.roll(valid,-2,axis=0)
    mask = np.stack([ok,ok & ~state],axis=-1)
    near = (state.astype('float32') @ corridor.T)>0
    idx = np.arange(672,len(start)-2)
    splits = {key:idx[(start[idx]>=a)&(start[idx+2]<b)] for key,a,b in SPLITS}
    np.savez_compressed(OUT/'graph_and_coordinates.npz',ids=meta.index,coordinates=meta[['Latitude','Longitude']],
                        edges=edges,prior=prior,corridor=corridor)
    return x,y,mask,near,edges,prior,splits


class Forecaster(nn.Module):
    def __init__(self, dim, variant, edges, prior):
        super().__init__()
        self.variant=variant
        self.enc=nn.Sequential(nn.Linear(dim,24),nn.ReLU(),nn.Linear(24,16),nn.ReLU())
        self.readout=nn.Sequential(nn.Linear(48,24),nn.ReLU(),nn.Linear(24,2))
        self.register_buffer('edges',torch.tensor(edges))
        self.register_buffer('prior',torch.tensor(prior).log())
        if variant=='dynamic':
            self.query=nn.Linear(16,8,bias=False)
            self.key=nn.Linear(16,8,bias=False)

    def forward(self,x):
        h=self.enc(x)
        region=(h.sum(1,keepdim=True)-h)/(h.shape[1]-1) if self.variant!='local' else torch.zeros_like(h)
        msg=torch.zeros_like(h)
        if self.variant in ['fixed','dynamic','shuffled']:
            logits=self.prior
            if self.variant=='dynamic':
                logits=logits+(self.query(h)[:,:,None]*self.key(h)[:,self.edges]).sum(-1)/(8**.5)
            msg=(h[:,self.edges]*logits.softmax(-1)[...,None]).sum(-2)
        return self.readout(torch.cat([h,region,msg],dim=-1))


def predict(model,x,idx):
    with torch.no_grad():
        return np.concatenate([
            model(torch.from_numpy(x[ii])).sigmoid().numpy() for ii in np.array_split(idx,(len(idx)+31)//32)])


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=False)
    start,flow,meta=load_series()
    x,y,mask,near,edges,prior,splits=build(start,flow,meta)
    val,test=splits['validation'],splits['evaluation']
    train=np.sort(np.random.default_rng(2023).choice(splits['train'],2400,replace=False))
    vcheck=val[::6]
    np.savez_compressed(OUT/'evaluation_targets.npz',ids=meta.index,end_times=(start[test]+pd.Timedelta(minutes=15)).to_numpy(),
                        y=y[test],mask=mask[test],near=near[test])
    records=[]; weekly=[]
    def evaluate(name,seed,pv,pt):
        np.savez_compressed(OUT/f'{name}_{seed}_forecast.npz',prob=pt.astype('float16'))
        for task,h in [('state',0),('onset',1),('corridor',1)]:
            mv=mask[val,:,h].copy(); mt=mask[test,:,h].copy()
            if task=='corridor':
                mv &= near[val]; mt &= near[test]
            cut=choose_cutoff(y[val,:,h],pv[:,:,h],mv)
            row=scores(y[test,:,h],pt[:,:,h],mt,cut)
            records.append(dict(model=name,seed=seed,task=task,**row))
            for period in np.unique(start[test].to_period('W')):
                sel=start[test].to_period('W')==period
                yy=y[test[sel],:,h][mt[sel]]
                if yy.any():
                    weekly.append(dict(model=name,seed=seed,task=task,week=str(period),
                                       ap=average_precision_score(yy,pt[sel,:,h][mt[sel]])))
        pd.DataFrame(records).to_csv(OUT/'metrics.csv',index=False)
        pd.DataFrame(weekly).to_csv(OUT/'weekly.csv',index=False)
        print(name,seed,[round(r['ap'],4) for r in records[-3:]],flush=True)

    # Calendar-only predictions trained on the same origins, with per-node shrinkage.
    groups=((start.day_of_week>=5)*24+start.hour).to_numpy()
    rate=np.empty((48,len(meta),2),'float32')
    counts=mask[train].sum(0)
    base=(y[train]*mask[train]).sum(0)/np.maximum(counts,1)
    for g in range(48):
        ii=train[groups[train]==g]
        rate[g]=((y[ii]*mask[ii]).sum(0)+20*base)/(mask[ii].sum(0)+20)
    evaluate('calendar',0,rate[groups[val]],rate[groups[test]])
    pv=np.empty_like(y[val],dtype='float32');pt=np.empty_like(y[test],dtype='float32')
    for h in range(2):
        ti,ni=np.nonzero(mask[train,:,h])
        j=np.random.default_rng(42+h).choice(len(ti),min(len(ti),100000),replace=False)
        model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,early_stopping=False,random_state=42)
        model.fit(x[train[ti[j]],ni[j]],y[train[ti[j]],ni[j],h])
        for ii,dest in [(val,pv),(test,pt)]:
            for first in range(0,len(ii),128):
                b=ii[first:first+128]
                dest[first:first+len(b),:,h]=model.predict_proba(x[b].reshape(-1,x.shape[-1]))[:,1].reshape(len(b),-1)
    evaluate('boosting',42,pv,pt)
    shuffled=np.stack([np.random.default_rng(700+i).choice(np.delete(np.arange(len(meta)),i),8,replace=False)
                       for i in range(len(meta))])
    for seed in [42,43]:
        for name in ['local','regional','fixed','shuffled','dynamic']:
            torch.manual_seed(seed); rng=np.random.default_rng(seed)
            model=Forecaster(x.shape[-1],name,shuffled if name=='shuffled' else edges,prior)
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            best=np.inf
            for epoch in range(15):
                for ii in np.array_split(rng.permutation(train),75):
                    out=model(torch.from_numpy(x[ii]))
                    losses=nn.functional.binary_cross_entropy_with_logits(out,torch.tensor(y[ii],dtype=torch.float32),reduction='none')
                    observed=torch.from_numpy(mask[ii]);loss=((losses*observed).sum((0,1))/observed.sum((0,1)).clamp_min(1)).mean()
                    opt.zero_grad();loss.backward();opt.step()
                pv=np.clip(predict(model,x,vcheck),1e-7,1-1e-7)
                ll=-(y[vcheck]*np.log(pv)+(1-y[vcheck])*np.log1p(-pv))
                score=((ll*mask[vcheck]).sum((0,1))/mask[vcheck].sum((0,1))).mean()
                if score<best:
                    best=score;weights=copy.deepcopy(model.state_dict())
            model.load_state_dict(weights);torch.save(weights,OUT/f'{name}_{seed}.pt')
            evaluate(name,seed,predict(model,x,val),predict(model,x,test))
    print('Stations',len(meta), 'splits', {k:len(v) for k,v in splits.items()},flush=True)


if __name__=='__main__':
    main()

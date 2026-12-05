"""Matched validation ablation and paired-seed testing for two small graph updates."""
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from s04_direct_flow_gnn import (BATCH, MESSAGE, PANEL, ROOT, WIDTH, FlowGNN,
                                 graph_matrix, load_panels, metrics, predict)

DEST = ROOT/'results/s04_refined_flow_gnn_v1'
KINDS = ('full', 'gate', 'two_scales', 'both')
SEEDS = (670, 671, 672)
EPOCHS = 24


def received(adjacency, payload, support):
    total = adjacency @ payload.flatten(1)
    return total.reshape_as(payload).transpose(0,1) / torch.where(support>0,support,1.)


class RefinedGNN(FlowGNN):
    def __init__(self, kind):
        super().__init__()
        self.two_scales = kind in ('two_scales','both')
        self.gated = kind in ('gate','both')
        if self.two_scales:
            self.near_weights = nn.ModuleList([nn.Linear(MESSAGE,WIDTH,bias=False) for _ in self.steps])
            for layer in self.near_weights:
                nn.init.zeros_(layer.weight)
        if self.gated:
            self.gates = nn.ModuleList([nn.Linear(WIDTH,1) for _ in self.steps])
            for gate in self.gates:
                nn.init.zeros_(gate.weight)
                nn.init.zeros_(gate.bias)

    def forward(self, history, graph_pair):
        full,near = graph_pair
        if not self.two_scales and not self.gated:
            return super().forward(history,full)
        known = history.isfinite().all(-1).float()
        x = torch.nan_to_num(history)
        state = self.encoder(torch.cat((x,x.diff(dim=-1)),dim=-1))
        senders = known.T.contiguous()
        full_support = (full @ senders).T.unsqueeze(-1)
        if self.two_scales:
            near_support = (near @ senders).T.unsqueeze(-1)
        for i,step in enumerate(self.steps):
            payload = (step.send(state)*known.unsqueeze(-1)).transpose(0,1).contiguous()
            wide = received(full,payload,full_support)
            gain = 2*self.gates[i](state).sigmoid() if self.gated else 1.
            hidden = step.update[0](torch.cat((state,gain*wide),dim=-1))
            if self.two_scales:
                close = received(near,payload,near_support)
                detail = torch.where(near_support>0,close-wide,0.)
                hidden = hidden + self.near_weights[i](gain*detail)
            state = state + step.update[2](step.update[1](hidden))
        return self.readout(state).squeeze(-1)


def fit(kind, seed, panels, graphs, mu, sd):
    key = f'{kind}_{seed}'
    log = DEST/(key+'.json')
    if log.exists():
        return json.loads(log.read_text())
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = RefinedGNN(kind)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    tr,val = panels['train'],panels['val']
    yval = val.target[val.mask].numpy()
    trace=[]
    best=np.inf
    start=time.monotonic()
    for epoch in range(EPOCHS):
        net.train()
        if epoch in (14,20):
            for group in optimizer.param_groups:
                group['lr']*=.4
        order=rng.permutation(len(tr.times))
        for lo in range(0,len(order),BATCH):
            ix=order[lo:lo+BATCH]
            pred=net(tr.history[ix],graphs)*sd+mu
            loss=((pred-tr.target[ix]).abs()*tr.mask[ix]).sum()/(len(ix)*len(mu)*100)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        pred_val=predict(net,val,graphs,mu,sd)
        mae=metrics(yval,pred_val)['mae']
        trace.append(mae)
        if mae < best:
            best=mae
            state=copy.deepcopy(net.state_dict())
        if (epoch+1)%6==0:
            print(key,epoch+1,'best validation MAE',round(best,4),flush=True)
    torch.save(state,DEST/(key+'.pt'))
    info=dict(kind=kind,seed=seed,val_mae=best,epoch=int(np.argmin(trace))+1,
              parameters=sum(p.numel() for p in net.parameters()),trace=trace,seconds=time.monotonic()-start)
    log.write_text(json.dumps(info,indent=2))
    return info


def main():
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    source=np.load(ROOT/'results/s04_core_inventory_2023/author_graph_2023.npz')
    ids=source['station_ids']
    assert np.array_equal(ids,np.load(PANEL/'station_ids.npy'))
    scalers=np.load(PANEL/'training_scalers.npz')
    mu,sd=(scalers[key] for key in ('local_mean','local_sd'))
    panels=load_panels(ids,mu,sd)
    mu,sd=torch.from_numpy(mu),torch.from_numpy(sd)
    graphs=tuple(graph_matrix(source['adjacency'],name) for name in ('full','local8'))
    trials=[fit(kind,SEEDS[0],panels,graphs,mu,sd) for kind in KINDS]
    candidate=min((row for row in trials if row['kind']!='full'),key=lambda row:row['val_mae'])['kind']
    print('First seed nominates',candidate,flush=True)
    for seed in SEEDS[1:]:
        for kind in ('full',candidate):
            trials.append(fit(kind,seed,panels,graphs,mu,sd))
    validation=pd.DataFrame(trials).drop(columns='trace')
    validation.to_csv(DEST/'validation.csv',index=False)
    finalists=('full',candidate)
    ranking=validation[validation.kind.isin(finalists)].groupby('kind').val_mae.mean()
    selected=ranking.idxmin()
    (DEST/'selection.json').write_text(json.dumps(dict(candidate=candidate,selected=selected,
        seeds=SEEDS,validation_means=ranking.to_dict(),epochs=EPOCHS),indent=2))
    rows=[]
    for kind in finalists:
        for seed in SEEDS:
            key=f'{kind}_{seed}'
            net=RefinedGNN(kind)
            net.load_state_dict(torch.load(DEST/(key+'.pt'),weights_only=True))
            truth,predictions=[],[]
            for split in ('2024','2025'):
                d=panels[split]
                y=d.target[d.mask].numpy()
                p=predict(net,d,graphs,mu,sd)
                assert p.shape==y.shape and np.isfinite(p).all()
                np.save(DEST/(key+'_'+split+'.npy'),p)
                rows.append(dict(model=kind,seed=seed,split=split,**metrics(y,p)))
                truth.append(y)
                predictions.append(p)
            rows.append(dict(model=kind,seed=seed,split='test',**metrics(np.concatenate(truth),np.concatenate(predictions))))
    scores=pd.DataFrame(rows)
    scores.to_csv(DEST/'scores.csv',index=False)
    print(scores.groupby(['model','split'])[['mae','rmse','wape']].mean(),flush=True)


if __name__=='__main__':
    main()

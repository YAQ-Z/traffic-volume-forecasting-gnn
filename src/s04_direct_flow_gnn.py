"""Predict all station flows jointly using two learned graph message-passing layers."""
import copy
import hashlib
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from s04_flow_panel import ROOT, OUT as PANEL, TEST, VAL, YEARS
from s04_flow_forecast import SEED, metrics

DEST = ROOT / 'results/s04_direct_flow_gnn_v1'
VARIANTS = ('local8', 'full', 'node_only')
EPOCHS = 16
BATCH = 16
WIDTH = 20
MESSAGE = 6


@dataclass
class Panel:
    history: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor
    times: np.ndarray


def load_panels(ids, mu, sd):
    parts = {split:[] for split in ('train','val','2024','2025')}
    for year in YEARS:
        folder = PANEL / str(year)
        times = np.load(folder/'times.npy')
        history = np.load(folder/'local.npy',mmap_mode='r')
        target = np.load(folder/'target.npy',mmap_mode='r')
        mask = np.load(folder/'eligible.npy',mmap_mode='r')
        segments = {'train':times<VAL,'val':(times>=VAL)&(times<TEST)}
        if year>=2024:
            segments[str(year)]=times>=TEST
        for split,sel in segments.items():
            if not sel.any():
                continue
            x = (history[sel]-mu[None,:,None])/sd[None,:,None]
            ok = mask[sel]
            y = target[sel]
            assert np.array_equal(ok,np.isfinite(x).all(-1)&np.isfinite(y))
            parts[split].append((x,np.nan_to_num(y),ok,times[sel]))
    result={}
    manifest=json.loads((PANEL/'splits.json').read_text())
    for split,part in parts.items():
        x,y,mask,times=(np.concatenate(values) for values in zip(*part))
        r,n=np.nonzero(mask)
        minute=times[r].astype('datetime64[m]').astype('int32')
        digest=hashlib.sha256(minute.tobytes()+n.astype('int16').tobytes()).hexdigest()
        assert digest==manifest[split]['row_sha256'] and x.shape[1]==len(ids)
        if split!='train':
            with np.load(PANEL/(split+'_index.npz')) as idx:
                assert np.array_equal(y[mask],idx['observed'])
        result[split]=Panel(torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(mask),times)
    return result


def graph_matrix(weights, variant):
    if variant=='node_only':
        return None
    if variant=='full':
        return torch.from_numpy(weights)
    # Stable sort breaks ties in catalog order, then retain the undirected union.
    idx=np.argsort(-weights,axis=1,kind='stable')[:,:8]
    local=np.zeros_like(weights)
    np.put_along_axis(local,idx,np.take_along_axis(weights,idx,axis=1),axis=1)
    return torch.from_numpy(np.maximum(local,local.T)).to_sparse().coalesce()


class NodeUpdate(nn.Module):
    def __init__(self):
        super().__init__()
        self.send=nn.Linear(WIDTH,MESSAGE)
        self.update=nn.Sequential(nn.Linear(WIDTH+MESSAGE,WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH))

    def forward(self,state,adjacency,known,weight_sum):
        message=self.send(state)
        if adjacency is None:
            inbox=torch.zeros_like(message)
        else:
            payload=(message*known.unsqueeze(-1)).transpose(0,1).contiguous()
            total=adjacency@payload.flatten(1)
            inbox=total.reshape_as(payload).transpose(0,1)/weight_sum
        return state+self.update(torch.cat((state,inbox),dim=-1))


class FlowGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(15,WIDTH),nn.SiLU())
        self.steps=nn.ModuleList([NodeUpdate(),NodeUpdate()])
        self.readout=nn.Linear(WIDTH,1)

    def forward(self,history,adjacency):
        # Sender validity depends only on past measurements, even at unscored nodes.
        known=history.isfinite().all(dim=-1).float()
        x=torch.nan_to_num(history)
        state=self.encoder(torch.cat((x,x.diff(dim=-1)),dim=-1))
        denominator=None
        if adjacency is not None:
            denom=(adjacency@known.T.contiguous()).T.unsqueeze(-1)
            denominator=torch.where(denom>0,denom,1.)
        for step in self.steps:
            state=step(state,adjacency,known,denominator)
        return self.readout(state).squeeze(-1)


@torch.inference_mode()
def predict(net,panel,adj,mu,sd):
    net.eval()
    out=[]
    for lo in range(0,len(panel.times),BATCH):
        sl=slice(lo,lo+BATCH)
        estimate=(net(panel.history[sl],adj)*sd+mu).clamp_min(0)
        out.append(estimate[panel.mask[sl]].numpy())
    return np.concatenate(out)


def train(name,panels,adj,mu,sd):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    net=FlowGNN()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    tr=panels['train']
    val=panels['val']
    truth=val.target[val.mask].numpy()
    best=np.inf
    trace=[]
    start=time.monotonic()
    for epoch in range(EPOCHS):
        net.train()
        if epoch in (9,13):
            for group in optimizer.param_groups:
                group['lr']*=.4
        order=rng.permutation(len(tr.times))
        for lo in range(0,len(order),BATCH):
            ix=order[lo:lo+BATCH]
            pred=net(tr.history[ix],adj)*sd+mu
            mask=tr.mask[ix]
            # Scale by a constant, so every eligible station/time has equal weight.
            loss=((pred-tr.target[ix]).abs()*mask).sum()/(len(ix)*len(mu)*100)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        val_pred=predict(net,val,adj,mu,sd)
        mae=metrics(truth,val_pred)['mae']
        trace.append(mae)
        if mae<best:
            best=mae
            weights=copy.deepcopy(net.state_dict())
        print(name,epoch+1,round(mae,4),round(time.monotonic()-start,1),flush=True)
    net.load_state_dict(weights)
    torch.save(weights,DEST/(name+'.pt'))
    record=dict(best_epoch=int(np.argmin(trace)+1),validation_mae=trace,seconds=time.monotonic()-start)
    (DEST/(name+'_fit.json')).write_text(json.dumps(record,indent=2))
    return net


def main():
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    source=np.load(ROOT/'results/s04_core_inventory_2023/author_graph_2023.npz')
    ids=source['station_ids']
    assert np.array_equal(ids,np.load(PANEL/'station_ids.npy'))
    weights=source['adjacency'].copy()
    scalers=np.load(PANEL/'training_scalers.npz')
    mu,sd=(scalers[key] for key in ('local_mean','local_sd'))
    panels=load_panels(ids,mu,sd)
    mu,sd=torch.from_numpy(mu),torch.from_numpy(sd)
    nets={}
    graphs={name:graph_matrix(weights,name) for name in VARIANTS}
    local=graphs['local8'].coalesce()
    np.savez_compressed(DEST/'local_graph.npz',station_ids=ids,
                        edges=local.indices().numpy(),weight=local.values().numpy())
    for name in VARIANTS:
        if (DEST/(name+'_fit.json')).exists():
            net=FlowGNN()
            net.load_state_dict(torch.load(DEST/(name+'.pt'),weights_only=True))
            nets[name]=net
        else:
            nets[name]=train(name,panels,graphs[name],mu,sd)
    chosen=min(('local8','full'),key=lambda name:min(json.loads((DEST/(name+'_fit.json')).read_text())['validation_mae']))
    (DEST/'selection.json').write_text(json.dumps(dict(selected_on_validation=chosen,
            local_edges=local._nnz()//2, full_edges=int(np.count_nonzero(weights)//2)),indent=2))
    rows=[]
    for name in VARIANTS:
        truth,pred=[],[]
        for split in ('val','2024','2025'):
            d=panels[split]
            y=d.target[d.mask].numpy()
            p=predict(nets[name],d,graphs[name],mu,sd)
            assert p.shape==y.shape and np.isfinite(p).all()
            rows.append(dict(model=name,split=split,**metrics(y,p)))
            np.save(DEST/(name+'_'+split+'.npy'),p)
            if split!='val':
                truth.append(y)
                pred.append(p)
        rows.append(dict(model=name,split='test',**metrics(np.concatenate(truth),np.concatenate(pred))))
    result=pd.DataFrame(rows)
    result.to_csv(DEST/'scores.csv',index=False)
    print('selected',chosen,'\n',result.to_string(index=False),flush=True)


if __name__=='__main__':
    main()

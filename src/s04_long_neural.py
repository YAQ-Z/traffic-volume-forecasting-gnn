"""Direct GNN and chronological patch LSTM on matched short/long S04 histories."""
import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from s04_long_models import Dataset, MODES, NFEATURES, DEST, PANEL, blocks, indices, summarize
from s04_refine_flow_gnn import RefinedGNN, received, ROOT, WIDTH, graph_matrix

EPOCHS=14
BATCH=12
SEED=670


class LongGraph(RefinedGNN):
    def __init__(self,mode):
        super().__init__('both')
        selected=[i for i in indices(mode) if not (88<=i<96) and i!=NFEATURES+1]
        self.register_buffer('older',torch.tensor(selected,dtype=torch.long))
        self.extra=None
        if selected:
            self.extra=nn.Linear(len(selected),WIDTH,bias=False)
            nn.init.zeros_(self.extra.weight)

    def forward(self,f,graphs):
        fine=f[:,:,88:96]
        recent=torch.cat((fine,fine.diff(dim=-1)),dim=-1)
        hidden=self.encoder[0](recent)
        if self.extra is not None:
            hidden=hidden+self.extra(f.index_select(-1,self.older))
        state=self.encoder[1](hidden)
        known=f[:,:,NFEATURES+1].eq(1).float()
        return self.propagate(state,known,graphs)

    def propagate(self,state,known,graphs):
        full,near=graphs
        supports=[(a@known.T.contiguous()).T.unsqueeze(-1) for a in graphs]
        for i,step in enumerate(self.steps):
            payload=(step.send(state)*known.unsqueeze(-1)).transpose(0,1).contiguous()
            wide=received(full,payload,supports[0])
            close=received(near,payload,supports[1])
            detail=torch.where(supports[1]>0,close-wide,0.)
            gain=2*self.gates[i](state).sigmoid()
            hidden=step.update[0](torch.cat((state,gain*wide),dim=-1))+self.near_weights[i](gain*detail)
            state=state+step.update[2](step.update[1](hidden))
        return self.readout(state).squeeze(-1)


class LongLSTM(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.recent=nn.Linear(1,8)
        self.rnn=nn.LSTM(8,12,batch_first=True)
        self.output=nn.Linear(12,1)
        self.older=nn.Linear(8,8)
        self.daily=nn.Linear(6,8)
        end={'2h':96,'24h':96,'day':101,'week':106,'month':111,'continuous30':111}[mode]
        self.periods=end-96
        side=list(range(96,end))+[i for i in indices(mode) if i>=NFEATURES and i!=NFEATURES+1]
        self.register_buffer('side',torch.tensor(side,dtype=torch.long))
        self.context=None
        if side:
            self.context=nn.Linear(len(side),12,bias=False)
        self.decode=nn.Sequential(nn.Linear(12,12),nn.SiLU(),nn.Linear(12,1))

    def forward(self,f,graphs):
        shape=f.shape[:-1]
        x=f.flatten(0,1)
        tokens=[]
        # Nested resolutions ordered from the coarse history to the most recent observations.
        if self.mode=='continuous30':
            tokens.append(self.daily(x[:,111:141].reshape(-1,5,6)))
        if self.mode!='2h':
            tokens.append(self.older(x[:,:88].reshape(-1,11,8)))
        tokens.append(self.recent(x[:,88:96,None]))
        _,(h,_)=self.rnn(torch.cat(tokens,dim=1).tanh())
        state=h[-1]
        if self.context is not None:
            state=state+self.context(x.index_select(-1,self.side))
        return (self.output(h[-1])+self.decode(state)).reshape(shape)


def run(family,seed):
    torch.set_num_threads(3)
    d=Dataset()
    source=np.load(ROOT/'results/s04_core_inventory_2023/author_graph_2023.npz')
    assert np.array_equal(source['station_ids'],d.ids)
    graphs=tuple(graph_matrix(source['adjacency'],k) for k in ('full','local8')) if family=='GNN' else None
    x=torch.from_numpy(d.x)
    mu,sd=torch.from_numpy(d.mu),torch.from_numpy(d.sd)
    labels=torch.from_numpy(np.nan_to_num(d.y))
    valid=torch.from_numpy(d.mask)
    modes=MODES if family=='GNN' else ('2h','24h','month','continuous30')
    if seed!=SEED:
        original=json.loads((DEST/f'{family}_{SEED}_selection.json').read_text())
        modes=tuple(dict.fromkeys(('2h',original['chosen'])))
    def new(mode):
        return LongGraph(mode) if family=='GNN' else LongLSTM(mode)
    def forecast(net,ix):
        with torch.inference_mode():
            pred=(net(x[ix],graphs)*sd+mu).clamp_min(0)
            return pred[valid[ix]].numpy(),labels[ix][valid[ix]].numpy()
    info={}
    for mode in modes:
        key=f'{family}_{mode}_{seed}'
        fitfile=DEST/(key+'.json')
        if fitfile.exists():
            info[mode]=json.loads(fitfile.read_text())['best_val']
            continue
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        net=new(mode)
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
        trace=[]
        best=np.inf
        started=time.monotonic()
        for epoch in range(EPOCHS):
            if epoch in (8,11):
                for group in opt.param_groups:
                    group['lr']*=.4
            net.train()
            for ix in blocks(rng.permutation(d.ix['train']),BATCH):
                pred=net(x[ix],graphs)*sd+mu
                loss=((pred-labels[ix]).abs()*valid[ix]).sum()/(len(ix)*len(mu)*100)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
                opt.step()
            net.eval()
            total=0.
            for ix in blocks(d.ix['val'],BATCH):
                p,y=forecast(net,ix)
                total+=np.abs(p-y).sum(dtype='float64')
            val=total/d.mask[d.ix['val']].sum()
            trace.append(float(val))
            if val<best:
                best=val
                state=copy.deepcopy(net.state_dict())
            if epoch in (0,6,EPOCHS-1):
                print(key,epoch+1,round(best,4),round(time.monotonic()-started,1),flush=True)
        info[mode]=float(best)
        torch.save(state,DEST/(key+'.pt'))
        fitfile.write_text(json.dumps(dict(best_val=float(best),trace=trace,
                       parameters=sum(p.numel() for p in net.parameters()),seed=seed),indent=2))
    chosen=min(info,key=info.get)
    (DEST/f'{family}_{seed}_selection.json').write_text(json.dumps(dict(chosen=chosen,val=info),indent=2))
    scores=[]
    for mode in modes:
        key=f'{family}_{mode}_{seed}'
        net=new(mode)
        net.load_state_dict(torch.load(DEST/(key+'.pt'),weights_only=True))
        net.eval()
        summarize(scores,family+'_'+str(seed),mode,d,lambda ix:forecast(net,ix),
                  ('val','2024','2025'),save=mode in (chosen,'2h'))
    pd.DataFrame(scores).to_csv(DEST/f'{family}_{seed}_scores.csv',index=False)
    print('Finished',family,seed,chosen,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('family',choices=['GNN','LSTM'])
    parser.add_argument('--seed',type=int,default=SEED)
    args=parser.parse_args()
    run(args.family,args.seed)

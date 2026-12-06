"""Feed all 2,880 quarter-hour values to trainable daily patches; no prefit baseline output."""
import argparse
import copy
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from s04_long_models import Dataset, DEST, PANEL, blocks, summarize, NFEATURES
from s04_long_neural import LongGraph, LongLSTM, EPOCHS, BATCH, SEED, WIDTH
from s04_full_lag_ridge import START,H
from s04_refine_flow_gnn import ROOT,graph_matrix


class Archive:
    def __init__(self,d):
        self.starts=((d.times.astype('datetime64[m]')-START)/np.timedelta64(15,'m')).astype('int64')
        qfile=DEST/'quarterly_by_station.npy'
        cfile=DEST/'daily_observed_counts.npy'
        if not cfile.exists():
            a=np.load(DEST/'quarterly_standardized.npy',mmap_mode='r')
            tempq=DEST/'quarterly_by_station_partial.npy'
            tempc=DEST/'daily_observed_partial.npy'
            q=np.lib.format.open_memmap(tempq,mode='w+',dtype='float32',shape=a.T.shape)
            c=np.lib.format.open_memmap(tempc,mode='w+',dtype='uint8',shape=(len(self.starts),len(d.ids),30))
            ends=self.starts[:,None]+np.arange(-29,1)*96
            for lo in range(0,len(d.ids),16):
                sl=slice(lo,lo+16)
                part=a[:,sl].copy()
                counts=np.empty((len(a)+1,part.shape[1]),np.int32)
                counts[0]=0
                np.cumsum(np.isfinite(part),axis=0,dtype='int32',out=counts[1:])
                c[:,sl,:]=(counts[ends]-counts[ends-96]).transpose(0,2,1)
                q[sl]=np.nan_to_num(part).T
            c.flush()
            q.flush()
            tempq.replace(qfile)
            tempc.replace(cfile)
        self.q=np.load(qfile,mmap_mode='r')
        self.c=np.load(cfile,mmap_mode='r')
        self.known=np.array(d.x[:,:,NFEATURES+1]==1)

    def batch(self,ix):
        a=np.empty((len(ix),self.q.shape[0],H),np.float32)
        for row,s in enumerate(self.starts[ix]):
            a[row]=self.q[:,s-H:s]
        return (torch.from_numpy(a).view(len(ix),self.q.shape[0],30,96),
                torch.from_numpy(self.c[ix].astype('float32')/96),torch.from_numpy(self.known[ix]).float())


class MonthlyGraph(LongGraph):
    def __init__(self):
        super().__init__('2h')
        self.day=nn.Linear(96,8)
        self.history=nn.Linear(30*9,WIDTH,bias=False)
        nn.init.zeros_(self.history.weight)

    def forward(self,inputs,graphs):
        raw,c,known=inputs
        recent=raw[:,:,-1,-8:]
        days=torch.cat((self.day(raw),c.unsqueeze(-1)),dim=-1)
        hidden=self.encoder[0](torch.cat((recent,recent.diff(dim=-1)),dim=-1))
        state=self.encoder[1](hidden+self.history(days.flatten(2)))
        return self.propagate(state,known,graphs)


class MonthlyLSTM(LongLSTM):
    def __init__(self):
        super().__init__('2h')
        self.day=nn.Linear(96,8)
        self.quality=nn.Linear(1,8,bias=False)

    def forward(self,inputs,graphs):
        raw,coverage,_=inputs
        b,n=raw.shape[:2]
        day=self.day(raw)+self.quality(coverage.unsqueeze(-1))
        recent=self.recent(raw[:,:,-1,-8:].unsqueeze(-1))
        tokens=torch.cat((day,recent),dim=2).reshape(b*n,38,8)
        _,(h,_)=self.rnn(tokens.tanh())
        return (self.output(h[-1])+self.decode(h[-1])).reshape(b,n)


def run(family,seed):
    torch.set_num_threads(3)
    d=Dataset()
    archive=Archive(d)
    source=np.load(ROOT/'results/s04_core_inventory_2023/author_graph_2023.npz')
    assert np.array_equal(source['station_ids'],d.ids)
    graphs=tuple(graph_matrix(source['adjacency'],k) for k in ('full','local8')) if family!='LSTM' else None
    if family=='NodeMLP':
        empty=torch.sparse_coo_tensor(torch.empty((2,0),dtype=torch.long),torch.empty(0),graphs[0].shape).coalesce()
        graphs=(empty,empty)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=MonthlyGraph() if family!='LSTM' else MonthlyLSTM()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    mu,sd=torch.from_numpy(d.mu),torch.from_numpy(d.sd)
    y=torch.from_numpy(np.nan_to_num(d.y))
    valid=torch.from_numpy(d.mask)
    suffix=f'{family}_raw30_{seed}'
    def forecast(ix):
        with torch.inference_mode():
            pred=(net(archive.batch(ix),graphs)*sd+mu).clamp_min(0)
            return pred[valid[ix]].numpy(),y[ix][valid[ix]].numpy()
    best=np.inf
    trace=[]
    started=time.monotonic()
    for epoch in range(EPOCHS):
        if epoch in (8,11):
            for g in optimizer.param_groups:
                g['lr']*=.4
        net.train()
        for ix in blocks(rng.permutation(d.ix['train']),BATCH):
            pred=net(archive.batch(ix),graphs)*sd+mu
            loss=((pred-y[ix]).abs()*valid[ix]).sum()/(len(ix)*len(mu)*100)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            optimizer.step()
        net.eval()
        total=0.
        for ix in blocks(d.ix['val'],BATCH):
            p,t=forecast(ix)
            total+=np.abs(p-t).sum(dtype='float64')
        mae=total/d.mask[d.ix['val']].sum()
        trace.append(float(mae))
        if mae<best:
            best=mae
            state=copy.deepcopy(net.state_dict())
        print(suffix,epoch+1,round(mae,4),round(time.monotonic()-started,1),flush=True)
    net.load_state_dict(state)
    net.eval()
    torch.save(state,DEST/(suffix+'.pt'))
    (DEST/(suffix+'.json')).write_text(json.dumps(dict(trace=trace,best_val=float(best),seed=seed,
             parameters=sum(p.numel() for p in net.parameters())),indent=2))
    scores=[]
    summarize(scores,family+'_'+str(seed),'raw30',d,forecast,('val','2024','2025'),True)
    pd.DataFrame(scores).to_csv(DEST/(suffix+'_scores.csv'),index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('family',choices=['GNN','LSTM','NodeMLP'])
    parser.add_argument('--seed',type=int,default=SEED)
    args=parser.parse_args()
    run(args.family,args.seed)

"""Station-adaptive direct GNN with trainable per-link filters of causal local changes."""
import copy
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from s04_weekly_gnn import Run,Forecast,DEST,BATCH,EPOCHS,SEEDS,blocks
from s04_flow_forecast import metrics


class EdgeForecast(Forecast):
    def __init__(self,dim,num_nodes,topology,communicate):
        super().__init__(dim)
        self.communicate=communicate
        row,col=np.nonzero(topology)
        self.register_buffer('receiver',torch.tensor(row,dtype=torch.long))
        self.register_buffer('sender',torch.tensor(col,dtype=torch.long))
        self.local=nn.Parameter(torch.zeros(num_nodes,9))
        self.links=nn.Parameter(torch.zeros(len(col),8))

    def forward(self,f,cost,known,graphs):
        pred=super().forward(f,cost,known,graphs)
        # Temporal surprises and their recent changes, with no future observations.
        s=torch.stack([f[:,:,7]-f[:,:,15],f[:,:,6]-f[:,:,14],f[:,:,5]-f[:,:,13],
                       f[:,:,7]-f[:,:,6],f[:,:,6]-f[:,:,5],f[:,:,5]-f[:,:,4],
                       f[:,:,7]-f[:,:,20],f[:,:,16]-f[:,:,15]],dim=-1)
        pred=pred+self.local[:,0]+(s*self.local[:,1:]).sum(-1)
        if self.communicate:
            sent=(s*known.unsqueeze(-1)).index_select(1,self.sender)
            signed=(sent*self.links.tanh()).sum(-1)
            pred=pred.index_add(1,self.receiver,signed)
        return pred


class EdgeRun(Run):
    def __init__(self):
        super().__init__()
        self.topology=np.load(DEST/'graphs.npz')['learned12']

    def model(self,kind):
        return EdgeForecast(self.x.shape[-1],len(self.d.ids),self.topology,kind=='predictive')

    def fit_edge(self,kind,seed):
        key=f'edge_{kind}_{seed}'
        path=DEST/(key+'.json')
        if path.exists(): return json.loads(path.read_text())['best']
        rng=np.random.default_rng(seed)
        torch.manual_seed(seed)
        net=self.model(kind)
        opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.0001)
        tr,val=self.d.ix['train'],self.d.ix['val']
        target=self.d.y[val][self.d.mask[val]]
        best=np.inf
        trace=[]
        start=time.monotonic()
        for epoch in range(EPOCHS):
            if epoch in (13,19,22):
                for g in opt.param_groups: g['lr']*=.45
            net.train()
            for ix in blocks(rng.permutation(tr),BATCH):
                pred=self.forward(net,ix,kind)
                loss=((pred-self.y[ix]).abs()*self.valid[ix]).sum()/(len(ix)*len(self.mu)*100.)
                loss=loss+.02*net.links.square().mean()+.005*net.local.square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
                opt.step()
            p=self.predict(net,kind,'val')
            mae=np.abs(p-target).mean(dtype='float64')
            trace.append(mae)
            if mae<best:
                best=mae
                state=copy.deepcopy(net.state_dict())
            if epoch in (0,7,15,EPOCHS-1):
                print(key,epoch+1,round(best,4),round(time.monotonic()-start,1),flush=True)
        torch.save(state,DEST/(key+'.pt'))
        path.write_text(json.dumps(dict(best=best,epoch=int(np.argmin(trace))+1,trace=trace),indent=2))
        return best

    def score_edges(self):
        rows=[]
        for kind in ('none','predictive'):
            for seed in SEEDS:
                key=f'edge_{kind}_{seed}'
                net=self.model(kind)
                net.load_state_dict(torch.load(DEST/(key+'.pt'),weights_only=True))
                tests=[]
                for split in ('val','2024','2025'):
                    p=self.predict(net,kind,split)
                    ix=self.d.ix[split]
                    y=self.d.y[ix][self.d.mask[ix]]
                    rows.append(dict(model='edge_'+kind,seed=seed,split=split,**metrics(y,p)))
                    if split!='val':
                        np.save(DEST/(key+'_'+split+'.npy'),p)
                        tests.append((y,p))
                y,p=(np.concatenate(v) for v in zip(*tests))
                rows.append(dict(model='edge_'+kind,seed=seed,split='test',**metrics(y,p)))
        pd.DataFrame(rows).to_csv(DEST/'edge_scores.csv',index=False)


if __name__=='__main__':
    torch.set_num_threads(3)
    run=EdgeRun()
    for seed in SEEDS:
        for kind in ('predictive','none'):
            run.fit_edge(kind,seed)
    run.score_edges()

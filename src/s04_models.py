"""AI-generated GNN prototypes, not reproductions of published architectures."""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from s04_core import HISTORY, LAGS


def rolling_adjacency(x, prior, candidates, k=8):
    """Causal pairwise-complete correlation of the 24 supplied historical slots."""
    r,m = x[...,:HISTORY],x[...,HISTORY:2*HISTORY]
    r = r*m
    count = m @ m.transpose(-1,-2)
    safe = count.clamp_min(1)
    sx = r @ m.transpose(-1,-2)
    sy = sx.transpose(-1,-2)
    cov = r @ r.transpose(-1,-2)-sx*sy/safe
    vx = (r*r) @ m.transpose(-1,-2)-sx*sx/safe
    vy = vx.transpose(-1,-2)
    corr = cov/(vx*vy).clamp_min(1e-8).sqrt()
    corr = torch.where((count>=18)&(vx>1e-6)&(vy>1e-6),corr.clamp(0,1),0)
    score = prior*(.25+.75*corr)
    score = score.masked_fill(~candidates,0)
    vals, inds = score.topk(k,dim=-1)
    a = torch.zeros_like(score).scatter(-1,inds,vals)
    return a/a.sum(-1,keepdim=True).clamp_min(1e-8)


class EventGraphNet(nn.Module):
    def __init__(self, features, data, kind, width=32):
        super().__init__()
        self.kind = kind
        self.encoder = nn.Sequential(nn.Linear(features,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU())
        self.self_layer = nn.Linear(width,width)
        self.message_layer = nn.Linear(width,width,bias=False)
        self.head = nn.Linear(width,6)
        self.register_buffer('adj',torch.tensor(data.graphs[kind]))
        self.register_buffer('prior',torch.tensor(np.exp(-data.distance/2).astype('float32')))
        self.register_buffer('candidates',torch.tensor(data.candidates))
        self.register_buffer('edge_lags',torch.tensor(data.edge_lags))
        if kind=='attention':
            self.query,self.key = nn.Linear(width,16,bias=False),nn.Linear(width,16,bias=False)
        if kind=='adaptive_static':
            self.query_embedding = nn.Parameter(torch.randn(data.n,16)*.1)
            self.key_embedding = nn.Parameter(torch.randn(data.n,16)*.1)

    def adjacency(self,x,h):
        if self.kind=='rolling':
            return rolling_adjacency(x,self.prior,self.candidates)
        if self.kind in ['attention','adaptive_static']:
            if self.kind=='attention':
                q,k = self.query(h),self.key(h)
            else:
                q,k = self.query_embedding,self.key_embedding
            logits = (q @ k.transpose(-1,-2))/4 + self.prior.clamp_min(1e-8).log()
            logits = logits.masked_fill(~self.candidates,-1e9)
            vals,inds = logits.topk(8,dim=-1)
            a = torch.zeros_like(logits).scatter(-1,inds,vals.softmax(dim=-1))
            return a
        return self.adj

    def forward(self,x,lag_x=None):
        h = self.encoder(x)
        if self.kind=='lag':
            assert lag_x is not None
            message = sum(torch.matmul(self.adj*(self.edge_lags==lag),self.encoder(lag_x[lag])) for lag in LAGS[1:])
        else:
            message = torch.matmul(self.adjacency(x,h),h)
        h = F.relu(self.self_layer(h)+self.message_layer(message))
        return self.head(h)


def masked_loss(logits,y,mask):
    loss = F.binary_cross_entropy_with_logits(logits,y,reduction='none')
    numer = (loss*mask).sum((0,1))
    denom = mask.sum((0,1))
    return (numer/denom.clamp_min(1))[denom>0].mean()


def lag_features(data,idx,kind):
    return {lag:torch.from_numpy(data.features(idx-lag)) for lag in LAGS[1:]} if kind=='lag' else None


def predict(model,data,idx,x=None,batch=96):
    model.eval(); predictions=[]
    with torch.no_grad():
        for start in range(0,len(idx),batch):
            ii=idx[start:start+batch]
            xx=data.features(ii) if x is None else x[start:start+batch]
            logits=model(torch.from_numpy(xx),lag_features(data,ii,model.kind))
            predictions.append(logits.sigmoid().numpy())
    return np.concatenate(predictions)


def fit(data,kind,seed,train_idx,validation_idx,epochs=25,train_x=None,val_x=None):
    torch.manual_seed(seed); torch.set_num_threads(2)
    x=data.features(train_idx) if train_x is None else train_x
    y,mask,_=data.labels(train_idx)
    vy,vm,_=data.labels(validation_idx)
    model=EventGraphNet(x.shape[-1],data,kind)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    rng=np.random.default_rng(seed)
    best,best_state,best_epoch=float('inf'),None,None
    history=[]
    for epoch in range(epochs):
        model.train();losses=[]
        for batch in np.array_split(rng.permutation(len(train_idx)),int(np.ceil(len(train_idx)/64))):
            logits=model(torch.from_numpy(x[batch]),lag_features(data,train_idx[batch],kind))
            loss=masked_loss(logits,torch.from_numpy(y[batch].astype('float32')),torch.from_numpy(mask[batch].astype('float32')))
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
            losses.append(float(loss.detach()))
        p=predict(model,data,validation_idx,val_x)
        pp=np.clip(p,1e-6,1-1e-6)
        loss=-(vy*np.log(pp)+(1-vy)*np.log(1-pp))
        score=float(((loss*vm).sum((0,1))/np.maximum(vm.sum((0,1)),1)).mean())
        history.append(dict(epoch=epoch+1,train_bce=float(np.mean(losses)),validation_bce=score))
        if score<best:
            best=score;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch+1
        if epoch%5==0 or epoch==epochs-1:
            print(f'{kind} seed={seed} epoch={epoch+1} validation_bce={score:.5f}',flush=True)
    model.load_state_dict(best_state)
    return model,history,best_epoch

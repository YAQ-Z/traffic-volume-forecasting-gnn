"""Small original pilot models; NOT reproductions of STGCN or Graph WaveNet."""
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LagGraphNet(nn.Module):
    """Shared lag encoder plus one graph message-passing layer and task heads."""
    def __init__(self, inputs, adjacency, outputs, horizons, graph=True, width=32):
        super().__init__()
        self.graph=graph
        self.register_buffer('adjacency',torch.as_tensor(adjacency))
        self.encoder=nn.Sequential(nn.Linear(inputs,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU())
        self.self_layer=nn.Linear(width,width)
        self.neighbor_layer=nn.Linear(width,width,bias=False) if graph else None
        self.classifier=nn.Linear(width,outputs)
        self.regressor=nn.Linear(width,horizons)

    def forward(self,x):
        h=self.encoder(x)
        message=self.self_layer(h)
        if self.graph:
            message=message+self.neighbor_layer(torch.matmul(self.adjacency,h))
        h=F.relu(message)
        return self.classifier(h),self.regressor(h)


def predict(model,x,indices,batch=128):
    model.eval()
    ps=[];rs=[]
    with torch.no_grad():
        for k in range(0,len(indices),batch):
            a,b=model(torch.from_numpy(x[indices[k:k+batch]]))
            ps.append(a.sigmoid().numpy());rs.append(b.numpy())
    return np.concatenate(ps),np.concatenate(rs)


def fit_neural(x,y,mask,reg_y,reg_mask,change,adj,train,val,kind,seed,epochs=12):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    model=LagGraphNet(x.shape[-1],adj,y.shape[-1],reg_y.shape[-1],graph=kind!='lag_mlp')
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    rng=np.random.default_rng(seed)
    history=[];best=float('inf');best_state=None
    # Same validation criterion for all neural ablations; no held-out labels used.
    v=val[::max(1,len(val)//1500)]
    for epoch in range(epochs):
        model.train();losses=[]
        for idx in np.array_split(rng.permutation(train),max(1,int(np.ceil(len(train)/64)))):
            logits,reg=model(torch.from_numpy(x[idx]))
            m=torch.from_numpy(mask[idx].astype(np.float32))
            target=torch.from_numpy(y[idx].astype(np.float32))
            weights=1+2*torch.from_numpy(change[idx].astype(np.float32)) if kind=='lag_gnn_joint' else 1
            loss=(F.binary_cross_entropy_with_logits(logits,target,reduction='none')*m*weights).sum()/m.sum().clamp_min(1)
            if kind=='lag_gnn_joint':
                rm=torch.from_numpy(reg_mask[idx].astype(np.float32))
                ry=torch.from_numpy(np.nan_to_num(reg_y[idx]).astype(np.float32))
                loss=loss+.1*(F.smooth_l1_loss(reg,ry,reduction='none')*rm).sum()/rm.sum().clamp_min(1)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            losses.append(float(loss.detach()))
        p,_=predict(model,x,v)
        yy=y[v][mask[v]];pp=np.clip(p[mask[v]],1e-6,1-1e-6)
        score=float(-(yy*np.log(pp)+(1-yy)*np.log(1-pp)).mean())
        history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_bce=score))
        if score<best:
            best=score;best_state=copy.deepcopy(model.state_dict())
        print(f'  {kind} epoch {epoch+1}: validation BCE={score:.4f}',flush=True)
    model.load_state_dict(best_state)
    return model,history

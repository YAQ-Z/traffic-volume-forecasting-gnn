"""Calendar-relative analogues and lag-informed traffic message passing, with matched ablations."""
import copy
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn

from s04_weekly_messages import DEST,PREVIOUS,DAY_LAGS,LAST,PRIOR_LAST,PRIOR_TARGET,ANALOG
from s04_long_models import Dataset,blocks
from s04_full_lag_ridge import START
from s04_flow_forecast import metrics

EPOCHS=24
BATCH=10
HIDDEN=32
PER_DAY=slice(69,185)
SEEDS=(670,671)


def distances(d):
    file=DEST/'day_distances.npy'
    if not file.exists():
        arr=np.load(PREVIOUS/'quarterly_standardized.npy',mmap_mode='r')
        offsets=-96*DAY_LAGS[:,None]+np.arange(-8,4)
        starts=((d.times.astype('datetime64[m]')-START)/np.timedelta64(15,'m')).astype('int64')
        tmp=DEST/'day_distances_partial.npy'
        out=np.lib.format.open_memmap(tmp,mode='w+',dtype='float16',shape=(len(starts),len(d.ids),29))
        for i,s in enumerate(starts):
            hist=arr[s+offsets].transpose(2,0,1)
            current=arr[s-8:s].T
            valid=np.isfinite(hist).all(-1)&np.isfinite(current).all(-1)[:,None]
            cost=np.mean((hist[:,:,:8]-current[:,None,:])**2,axis=-1)
            out[i]=np.where(valid,np.minimum(cost,100.),-1.)
        out.flush()
        tmp.replace(file)
    return torch.from_numpy(np.load(file,mmap_mode='c'))


def aggregate(a,msg):
    src=msg.transpose(0,1).contiguous()
    return (a@src.flatten(1)).reshape_as(src).transpose(0,1)


class Transport(nn.Module):
    def __init__(self):
        super().__init__()
        self.send=nn.Linear(HIDDEN,6)
        self.gate=nn.Linear(HIDDEN,3)
        self.update=nn.Sequential(nn.Linear(HIDDEN+3*12,HIDDEN),nn.SiLU(),nn.Linear(HIDDEN,HIDDEN))

    def forward(self,h,signal,graphs,known,supports):
        msg=torch.cat((self.send(h),signal),dim=-1)
        if graphs is None:
            inbox=[torch.zeros_like(msg)]*3
        else:
            masked=msg*known.unsqueeze(-1)
            gain=2*self.gate(h).sigmoid()
            inbox=[gain[:,:,i:i+1]*aggregate(a,masked)/den for i,(a,den) in enumerate(zip(graphs,supports))]
        return h+self.update(torch.cat([h,*inbox],dim=-1))


class Forecast(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.mix_logit=nn.Parameter(torch.tensor(0.))
        self.temperature=nn.Parameter(torch.tensor(-2.8))
        self.register_buffer('weekly',torch.tensor(DAY_LAGS%7==0))
        self.encode=nn.Sequential(nn.Linear(dim+6,48),nn.SiLU(),nn.Linear(48,HIDDEN),nn.SiLU())
        self.layers=nn.ModuleList([Transport(),Transport()])
        self.out=nn.Linear(HIDDEN,1)
        nn.init.zeros_(self.out.bias)
        self.anchor_mix=nn.Linear(HIDDEN,1)

    def forward(self,f,cost,known,graphs):
        valid=cost>=0
        self_cost=cost.clamp_min(0)
        supports=None
        if graphs is None:
            joint=self_cost
        else:
            supports=[aggregate(a,known.unsqueeze(-1)).clamp_min(1e-8) for a in graphs]
            a=graphs[1]
            denom=aggregate(a,valid.float())
            nearby=aggregate(a,self_cost)/denom.clamp_min(1e-8)
            joint=self_cost+self.mix_logit.sigmoid()*torch.where(denom>0,nearby-self_cost,0.)
        temp=torch.nn.functional.softplus(self.temperature)+.005
        tokens=f[:,:,PER_DAY].reshape(*f.shape[:2],29,4)
        contrasts=[]
        for pool in (valid,valid & self.weekly):
            logits=(-joint/temp).masked_fill(~pool,-1e8)
            w=torch.softmax(logits,dim=-1)*pool
            analog=(w.unsqueeze(-1)*tokens).sum(dim=2)
            fallback=torch.stack((f[:,:,PRIOR_LAST],f[:,:,PRIOR_TARGET],f[:,:,PRIOR_TARGET+1],
                                  f[:,:,PRIOR_TARGET]-f[:,:,PRIOR_LAST]),dim=-1)
            analog=torch.where(pool.any(-1,keepdim=True),analog,fallback)
            contrasts.extend([analog[:,:,1],analog[:,:,3],analog[:,:,2]-analog[:,:,1]])
        local=torch.stack(contrasts,dim=-1)
        h=self.encode(torch.cat((f,local),dim=-1))
        signal=torch.stack((f[:,:,LAST]-f[:,:,PRIOR_LAST],f[:,:,LAST]-f[:,:,LAST-1],
                           f[:,:,LAST-1]-f[:,:,LAST-2],f[:,:,LAST]-local[:,:,0],
                           f[:,:,LAST]-local[:,:,3],local[:,:,4]),dim=-1)
        for layer in self.layers:
            h=layer(h,signal,graphs,known,supports)
        w=self.anchor_mix(h).squeeze(-1).sigmoid()
        return w*f[:,:,LAST]+(1-w)*local[:,:,3]+self.out(h).squeeze(-1)


class Run:
    def __init__(self):
        self.d=d=Dataset()
        self.x=torch.from_numpy(np.load(DEST/'features.npy',mmap_mode='c'))
        self.cost=distances(d)
        self.known=torch.from_numpy(np.array(d.x[:,:,142]==1,dtype=np.float32))
        self.y=torch.from_numpy(np.nan_to_num(d.y))
        self.valid=torch.from_numpy(d.mask)
        self.mu,self.sd=torch.from_numpy(d.mu),torch.from_numpy(d.sd)
        data=np.load(DEST/'graphs.npz')
        assert np.array_equal(data['station_ids'],d.ids)
        self.graphs={'none':None}
        full=torch.from_numpy(data['full'])
        for kind,prefix in [('geographic','geo'),('predictive','learned')]:
            self.graphs[kind]=(full,*[torch.from_numpy(data[prefix+k]).to_sparse().coalesce() for k in ('12','2')])

    def forward(self,net,ix,kind):
        p=net(self.x[ix].float(),self.cost[ix].float(),self.known[ix],self.graphs[kind])
        return p*self.sd+self.mu

    @torch.inference_mode()
    def predict(self,net,kind,split):
        net.eval()
        p=[]
        for ix in blocks(self.d.ix[split],BATCH):
            p.append(self.forward(net,ix,kind).clamp_min(0)[self.valid[ix]].numpy())
        p=np.concatenate(p)
        assert np.isfinite(p).all()
        return p

    def fit(self,kind,seed):
        key=f'{kind}_{seed}'
        tracefile=DEST/(key+'.json')
        if tracefile.exists():
            return json.loads(tracefile.read_text())['best']
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        net=Forecast(self.x.shape[-1])
        opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.0001)
        tr=self.d.ix['train']
        val=self.d.ix['val']
        truth=self.d.y[val][self.d.mask[val]]
        trace=[]
        best=np.inf
        start=time.monotonic()
        for epoch in range(EPOCHS):
            if epoch in (13,19,22):
                for g in opt.param_groups:
                    g['lr']*=.45
            net.train()
            for ix in blocks(rng.permutation(tr),BATCH):
                pred=self.forward(net,ix,kind)
                loss=((pred-self.y[ix]).abs()*self.valid[ix]).sum()/(len(ix)*len(self.mu)*100.)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
                opt.step()
            p=self.predict(net,kind,'val')
            mae=np.abs(p-truth).mean(dtype='float64')
            trace.append(mae)
            if mae<best:
                best=mae
                state=copy.deepcopy(net.state_dict())
            if epoch in (0,7,15,EPOCHS-1):
                print(key,epoch+1,round(best,4),round(time.monotonic()-start,1),flush=True)
        torch.save(state,DEST/(key+'.pt'))
        tracefile.write_text(json.dumps(dict(best=best,epoch=int(np.argmin(trace)+1),trace=trace),indent=2))
        return best

    def score(self,kinds):
        rows=[]
        for seed in SEEDS:
            for kind in kinds:
                key=f'{kind}_{seed}'
                net=Forecast(self.x.shape[-1])
                net.load_state_dict(torch.load(DEST/(key+'.pt'),weights_only=True))
                tests=[]
                for split in ('val','2024','2025'):
                    p=self.predict(net,kind,split)
                    ix=self.d.ix[split]
                    y=self.d.y[ix][self.d.mask[ix]]
                    rows.append(dict(model=kind,seed=seed,split=split,**metrics(y,p)))
                    if split!='val':
                        np.save(DEST/(key+'_'+split+'.npy'),p)
                        tests.append((y,p))
                y,p=(np.concatenate(v) for v in zip(*tests))
                rows.append(dict(model=kind,seed=seed,split='test',**metrics(y,p)))
        pd.DataFrame(rows).to_csv(DEST/'scores.csv',index=False)


def main():
    torch.set_num_threads(3)
    runner=Run()
    values={k:runner.fit(k,SEEDS[0]) for k in ('none','geographic','predictive')}
    chosen=min(('geographic','predictive'),key=values.get)
    (DEST/'selection.json').write_text(json.dumps(dict(chosen=chosen,validation=values,primary='MAE',
            baseline_target=.95,graph_target=.90),indent=2))
    print('Selected',chosen,values,flush=True)
    for kind in ('none',chosen):
        runner.fit(kind,SEEDS[1])
    runner.score(('none',chosen))


if __name__=='__main__':
    main()

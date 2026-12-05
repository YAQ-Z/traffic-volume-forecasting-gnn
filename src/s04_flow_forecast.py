"""Compare five direct 15-minute flow forecasters on identical station/time rows."""
import copy
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from torch import nn

from s04_flow_panel import HISTORY, OUT, TEST, VAL, YEARS

SEED = 670
BATCH = 2048
EPOCHS = 8
MODELS = ['ARIMA', 'Ridge', 'HistGB', 'LSTM', 'GraphLSTM']


@dataclass
class Rows:
    x: np.ndarray
    y: np.ndarray
    node: np.ndarray
    minute: np.ndarray


def read_rows(neighbor_file='neighbor'):
    parts = {s: [] for s in ('train','val','2024','2025')}
    for year in YEARS:
        folder = OUT / str(year)
        load = lambda name: np.load(folder / (name + '.npy'), mmap_mode='r')
        times, eligible = load('times'), load('eligible')
        local, neighbor, target = load('local'), load(neighbor_file), load('target')
        segments = {'train': times < VAL, 'val': (times >= VAL) & (times < TEST)}
        if year >= 2024:
            segments[str(year)] = times >= TEST
        for split, selected in segments.items():
            if not selected.any():
                continue
            r, c = np.nonzero(eligible & selected[:, None])
            x = np.stack([local[r, c], neighbor[r, c]], axis=2)
            parts[split].append((x, target[r, c], c.astype(np.int16),
                                 times[r].astype('datetime64[m]').astype(np.int32)))
    return {s: Rows(*(np.concatenate(column) for column in zip(*p))) for s,p in parts.items()}


def normalize(rows, nodes, scaler_name='training_scalers'):
    tr = rows['train']
    count = np.bincount(tr.node, minlength=nodes)
    assert count.min() > 0
    def mean_sd(values, allow_missing=False):
        finite = np.isfinite(values)
        if not allow_missing:
            assert finite.all()
        denom = np.maximum(1, np.bincount(tr.node[finite], minlength=nodes))
        avg = np.bincount(tr.node[finite], values[finite], minlength=nodes) / denom
        sq = np.square(values[finite].astype('float64'))
        var = np.bincount(tr.node[finite], sq, minlength=nodes) / denom - avg**2
        return avg.astype('float32'), np.sqrt(np.maximum(var,1)).astype('float32')
    mu, sd = mean_sd(tr.y)
    nei_mu, nei_sd = mean_sd(tr.x[:, -1, 1], True)
    np.savez(OUT/(scaler_name+'.npz'), local_mean=mu,local_sd=sd,neighbor_mean=nei_mu,neighbor_sd=nei_sd)
    for split in rows.values():
        for lo in range(0,len(split.y),65536):
            sl = slice(lo,lo+65536)
            n = split.node[sl]
            for channel, m, scale in [(0,mu,sd),(1,nei_mu,nei_sd)]:
                x = split.x[sl,:,channel]
                x -= m[n,None]
                x /= scale[n,None]
                np.nan_to_num(x,copy=False)
    return mu, sd


def local_features(d):
    return np.ascontiguousarray(d.x[:,:,0])


class TrafficNet(nn.Module):
    def __init__(self, graph):
        super().__init__()
        self.graph = graph
        self.mix = nn.Linear(2, 8)
        self.lstm = nn.LSTM(8,12,batch_first=True)
        self.out = nn.Linear(12,1)

    def forward(self, x):
        if not self.graph:
            x = torch.stack((x[:,:,0],torch.zeros_like(x[:,:,0])),dim=2)
        signal = self.mix(x).tanh()
        states, _ = self.lstm(signal)
        return self.out(states[:,-1]).squeeze(-1)


def network_predict(net, d, mu, sd):
    net.eval()
    pred = np.empty(len(d.y),np.float32)
    with torch.inference_mode():
        for lo in range(0,len(pred),8192):
            sl = slice(lo,lo+8192)
            n = d.node[sl]
            pred[sl] = np.maximum(0,net(torch.from_numpy(d.x[sl])).numpy()*sd[n]+mu[n])
    return pred


def train_neural(tr, val, mu, sd, graph, name):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = TrafficNet(graph)
    optimizer = torch.optim.Adam(net.parameters(),lr=0.003)
    target = torch.from_numpy((tr.y-mu[tr.node])/sd[tr.node])
    scale = torch.from_numpy(sd[tr.node]/sd.mean())
    features = torch.from_numpy(tr.x)
    best, best_state, trace = np.inf, None, []
    for epoch in range(EPOCHS):
        net.train()
        if epoch in (4,6):
            for group in optimizer.param_groups:
                group['lr'] *= 0.4
        order = rng.permutation(len(tr.y))
        for lo in range(0,len(order),BATCH):
            ix = torch.from_numpy(order[lo:lo+BATCH])
            optimizer.zero_grad(set_to_none=True)
            loss = ((net(features[ix])-target[ix]).abs()*scale[ix]).mean()
            loss.backward()
            optimizer.step()
        val_pred = network_predict(net,val,mu,sd)
        score = float(np.abs(val_pred-val.y).mean(dtype='float64'))
        trace.append(score)
        if score < best:
            best, best_state = score, copy.deepcopy(net.state_dict())
        print(name,'epoch',epoch+1,'validation MAE',round(score,4),flush=True)
    net.load_state_dict(best_state)
    torch.save(best_state,OUT/(name+'.pt'))
    (OUT/(name+'_training.json')).write_text(json.dumps(dict(validation_mae=trace,best_epoch=int(np.argmin(trace)+1))))
    return lambda d: network_predict(net,d,mu,sd)


def fit(name, rows, mu, sd):
    tr = rows['train']
    z = (tr.y-mu[tr.node])/sd[tr.node]
    if name == 'ARIMA':
        # Conditional least squares per station, ARIMA(1,1,0) with drift.
        x = (tr.x[:,-1,0]-tr.x[:,-2,0]).astype('float64')
        y = (z-tr.x[:,-1,0]).astype('float64')
        by = lambda v: np.bincount(tr.node,weights=v,minlength=len(mu))
        n = by(None)
        xm, ym = by(x)/n, by(y)/n
        xc, yc = x-xm[tr.node], y-ym[tr.node]
        v = by(xc*xc)
        phi = np.clip(np.divide(by(xc*yc),v,out=np.zeros_like(v),where=v>0),-0.999,0.999)
        drift = ym - phi*xm
        np.savez(OUT/'ARIMA.npz',phi=phi,drift=drift)
        def predict(d):
            n = d.node
            last = d.x[:,-1,0]
            p = last + drift[n] + phi[n]*(last-d.x[:,-2,0])
            return np.maximum(0,p*sd[n]+mu[n]).astype('float32')
        return predict
    if name in ('LSTM','GraphLSTM'):
        return train_neural(tr,rows['val'],mu,sd,name=='GraphLSTM',name)
    model = (Ridge(alpha=1.) if name=='Ridge' else HistGradientBoostingRegressor(
        max_iter=100,max_leaf_nodes=31,learning_rate=.10,min_samples_leaf=50,
        early_stopping=False,random_state=SEED))
    model.fit(local_features(tr),z)
    joblib.dump(model,OUT/(name+'.joblib'))
    def predict(d):
        p = np.empty(len(d.y),np.float32)
        for lo in range(0,len(p),65536):
            sl = slice(lo,lo+65536)
            n = d.node[sl]
            p[sl] = np.maximum(0,model.predict(np.ascontiguousarray(d.x[sl,:,0]))*sd[n]+mu[n])
        return p
    return predict


def metrics(y,p):
    e = p.astype('float64')-y
    return dict(n=len(y),mae=float(np.abs(e).mean()),rmse=float(np.sqrt(np.mean(e*e))),
                wape=float(np.abs(e).sum()/y.sum(dtype='float64')))


def main():
    torch.set_num_threads(3)
    rows = read_rows()
    ids = np.load(OUT/'station_ids.npy')
    manifest = {}
    for split,d in rows.items():
        digest = hashlib.sha256(d.minute.tobytes()+d.node.tobytes()).hexdigest()
        manifest[split] = dict(rows=len(d.y),station_count=len(np.unique(d.node)),dates=len(np.unique(d.minute//1440)),
                               row_sha256=digest,origin_count=len(np.unique(d.minute)))
        if split != 'train':
            np.savez(OUT/(split+'_index.npz'),minute=d.minute,node_index=d.node,observed=d.y)
    (OUT/'splits.json').write_text(json.dumps(manifest,indent=2))
    print(manifest,flush=True)
    mu, sd = normalize(rows,len(ids))
    records=[]
    for name in MODELS:
        started = time.monotonic()
        predict = fit(name,rows,mu,sd)
        duration = time.monotonic()-started
        for split in ('val','2024','2025'):
            d = rows[split]
            p = predict(d)
            assert p.shape==d.y.shape and np.isfinite(p).all()
            np.save(OUT/(name+'_'+split+'.npy'),p)
            result = dict(model=name,split=split,fit_seconds=duration,**metrics(d.y,p))
            records.append(result)
            print(result,flush=True)
        tests = ['2024','2025']
        y = np.concatenate([rows[s].y for s in tests])
        p = np.concatenate([np.load(OUT/(name+'_'+s+'.npy')) for s in tests])
        records.append(dict(model=name,split='test',fit_seconds=duration,**metrics(y,p)))
        pd.DataFrame(records).to_csv(OUT/'scores.csv',index=False)
    # Paired moving-week block bootstrap, sampled separately within each test year.
    daily = []
    for split in ('2024','2025'):
        d = rows[split]
        day = d.minute//1440
        day -= day.min()
        base = np.load(OUT/('LSTM_'+split+'.npy'))
        graph = np.load(OUT/('GraphLSTM_'+split+'.npy'))
        diff = np.abs(graph-d.y)-np.abs(base-d.y)
        daily.append((np.bincount(day,weights=diff),np.bincount(day)))
    rng=np.random.default_rng(SEED)
    delta=[] 
    for _ in range(3000):
        total, count = 0.,0
        for errs, nums in daily:
            days=len(errs)
            starts=rng.integers(days,size=(days+6)//7)
            ix=((starts[:,None]+np.arange(7))%days).ravel()[:days]
            total+=errs[ix].sum()
            count+=nums[ix].sum()
        delta.append(total/count)
    (OUT/'paired_graph_delta.json').write_text(json.dumps(dict(
        graph_minus_lstm_mae=sum(a.sum() for a,b in daily)/sum(b.sum() for a,b in daily),
        weekly_bootstrap_95=np.quantile(delta,[.025,.975]).tolist()),indent=2,default=float))


if __name__=='__main__':
    main()

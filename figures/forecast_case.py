"""Reconstruct a held-out corridor example, rolling predictions and a fixed-origin rollout."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

BASE = Path(__file__).resolve().parent
DAY = np.timedelta64(15, 'm')
START = np.datetime64('2020-12-01T00:00', 'm')
H = 30 * 96
SEED = 670

def hour(slot):
    t = pd.Timestamp(START + int(slot) * DAY)
    return 24 * t.weekday() + t.hour

def inputs(history, summaries, lags):
    # history ends immediately before the forecast interval; missing quarters match training.
    raw = np.nan_to_num(history.T).reshape(-1, 30, 96)
    recent = raw[:, -1, -8:]
    hist = history[H - lags[:, None] * 96 + np.arange(-8, 4)].transpose(2, 0, 1)
    ok = np.isfinite(hist).all(-1)
    hist = np.nan_to_num(hist)
    distance = np.mean((hist[:, :, :8] - recent[:, None, :])**2, axis=-1)
    week = ok & (lags % 7 == 0)
    fallback = np.column_stack((recent, np.repeat(recent[:, -1:], 4, axis=1)))
    weekly = summaries(hist, week, distance * 0, fallback)
    analogue = summaries(hist, ok, distance / .04, weekly)
    weekly_sim = summaries(hist, week, distance / .08, weekly)
    chunks = raw.reshape(len(raw), 30, 8, 12).mean(-1)
    profile = np.column_stack([chunks[:, np.arange(30, 0, -1) % 7 == k].mean(1) for k in range(7)])
    per_day = np.stack((hist[:,:,7], hist[:,:,8], hist[:,:,9], hist[:,:,8]-hist[:,:,7]), axis=-1)
    coverage = np.isfinite(history.T).reshape(-1, 30, 96).sum(-1).astype('float32') / 96
    features = np.column_stack((recent, weekly, analogue[:, 8], analogue, weekly_sim, raw[:, -1, -24:],
               per_day.reshape(len(raw), -1), profile, coverage, week.sum(1)/4, ok.mean(1)))
    known = np.isfinite(history[-8:]).all(0)
    cost = np.where(ok & known[:, None], np.minimum(distance, 100.), -1.)
    tensor = lambda x: torch.from_numpy(x.astype('float16').astype('float32'))[None]
    return tensor(features), tensor(cost), torch.from_numpy(known.astype('float32'))[None], raw.reshape(len(raw), H), coverage

def select_case(q, tau, graph, stations, panel, week, long, mu, sd):
    # Chronological search within 2024, stable station-ID order. An illustrative GNN hit,
    # evaluated against two graph-free models at the same issue time. No tuning of threshold.
    times = np.load(panel/'2024/times.npy')
    slots = ((times.astype('datetime64[m]')-START)/DAY).astype(int)
    eligible = np.load(panel/'2024/eligible.npy', mmap_mode='r')
    edges = graph['learned12'] > 0
    lat, lon = stations.Latitude.to_numpy(), stations.Longitude.to_numpy()
    dist = 111.2 * np.hypot(lat-lat[:,None],(lon-lon[:,None])*np.cos(np.deg2rad((lat+lat[:,None])/2)))
    same = lambda name: stations[name].to_numpy()[:, None] == stations[name].to_numpy()
    edges &= same('Fwy') & same('Dir') & (dist >= .35) & (dist <= 6)
    arrays = [np.load(week/f'{k}_{seed}_2024.npy', mmap_mode='r') for k in ('predictive','none') for seed in (670,671)]
    lstm = np.load(long/'LSTM_670_raw30_2024.npy', mmap_mode='r')
    pos = np.r_[0, np.cumsum(eligible.sum(1))]
    audit = np.zeros(4, int)
    for i, slot in enumerate(slots):
        stamp = pd.Timestamp(times[i])
        if not (6 <= stamp.hour < 20): continue
        w = np.arange(slot-3,slot+3)
        cut = np.stack([tau[hour(z)] for z in w])
        margin = (q[w]-cut)*sd
        cutoff = cut*sd+mu
        target = (margin[1:3] <= 0).all(0) & (margin[3:5] > 0).all(0) & (margin[3] > .05*cutoff[3]) & (margin[3]>25)
        source = (margin[0:2] <= 0).any(0) & (margin[2:4]>0).all(0) & (margin[2]>.05*cutoff[2]) & (margin[2]>25)
        eligible_nodes = np.flatnonzero(eligible[i])
        preds = np.stack([a[pos[i]:pos[i+1]] for a in [*arrays,lstm]])
        above = preds > cutoff[3,eligible_nodes]
        receivers = eligible_nodes[above[:2].all(0)&(~above[2:]).all(0)&target[eligible_nodes]]
        audit += [target.sum(), source.sum(),len(receivers),np.count_nonzero(edges[np.flatnonzero(target)][:,source])]
        for b in receivers:
            candidates = np.flatnonzero(edges[b] & source & np.isfinite(q[slot-8:slot+4]).all(0))
            if len(candidates) and np.isfinite(q[slot-10:slot+4,b]).all():
                a = candidates[np.argmin(dist[b,candidates])]
                return i, slot, int(a), int(b), float(dist[b,a])
    raise RuntimeError(f'No matching corridor event. Candidate counts: {audit}, links: {edges.sum()}')

def run(project):
    sys.path.insert(0,str(project/'src'))
    from s04_weekly_gnn import Forecast
    from s04_weekly_messages import summaries, DAY_LAGS
    torch.set_num_threads(3)
    results=project/'results'
    panel,week,long=[results/k for k in ('s04_flow_forecast_v1','s04_weekly_messages_v1','s04_long_history_v1')]
    ids=np.load(panel/'station_ids.npy')
    stations=pd.read_csv(results/'s04_core_inventory_2023/stations.csv',low_memory=False).set_index('ID').loc[ids]
    graph=np.load(week/'graphs.npz')
    assert np.array_equal(ids,graph['station_ids'])
    q=np.load(long/'quarterly_standardized.npy',mmap_mode='r')
    scalers=np.load(panel/'training_scalers.npz')
    mu,sd=scalers['local_mean'],scalers['local_sd']
    tau=np.load(week/'hour_of_week_training_p90.npy')
    i,t,a,b,km=select_case(q,tau,graph,stations,panel,week,long,mu,sd)
    print('Selected',str(START+t*DAY),ids[a], ids[b],km,flush=True)
    graphs=(torch.from_numpy(graph['full']),*[torch.from_numpy(graph[k]).to_sparse().coalesce() for k in ('learned12','learned2')])
    nets={}
    dim=np.load(week/'features.npy',mmap_mode='r').shape[-1]
    for k in ('predictive','none'):
        net=Forecast(dim);net.load_state_dict(torch.load(week/f'{k}_{SEED}.pt',map_location='cpu',weights_only=True));nets[k]=net.eval()
    beta=np.load(long/'raw_30d_ridge.npz')['coefficients'].astype('float32')

    @torch.inference_mode()
    def predict(history, kinds):
        f,c,m,raw,cov=inputs(history,summaries,DAY_LAGS)
        out={}
        for k in kinds:
            if k=='Ridge':
                z=raw@beta[:H]+cov@beta[H:-1]+beta[-1]
            else:
                z=nets[k](f,c,m,graphs if k=='predictive' else None)[0].numpy()
            out[k]=np.maximum(0,z*sd+mu)
        return out

    # Replay the archived sampled origin before predicting additional unscored quarters.
    eligible=np.load(panel/'2024/eligible.npy',mmap_mode='r')
    offset=eligible[:i].sum()
    flag=eligible[i]
    rolling={k:[] for k in ('predictive','none','Ridge')}
    slots=np.arange(t-3,t+4)
    for s in slots:
        pr=predict(q[s-H:s], rolling)
        for k in rolling: rolling[k].append(pr[k])
        if s==t:
            for k in ('predictive','none'):
                cached=np.load(week/f'{k}_{SEED}_2024.npy',mmap_mode='r')[offset:offset+flag.sum()]
                np.testing.assert_allclose(pr[k][flag],cached,rtol=1e-5,atol=.03)
    # Frozen issue-time station availability. Never append future observed quarters to the recursion.
    active=np.isfinite(q[t-8:t]).all(0)
    hist=q[t-H:t].copy()
    forecast=[]
    for step in range(4):
        flow=predict(hist,['predictive'])['predictive']
        forecast.append(np.where(active,flow,np.nan))
        hist=np.concatenate((hist[1:],np.where(active,(flow-mu)/sd,np.nan)[None]))
    truth=q[slots]*sd+mu
    threshold=np.stack([tau[hour(s)]*sd+mu for s in slots])
    outputs=BASE/'case_data.npz'
    np.savez_compressed(outputs,ids=ids,lat=stations.Latitude,lon=stations.Longitude,slots=slots,
        times=(START+slots*DAY).astype('datetime64[m]'),a=a,b=b,km=km,truth=truth,threshold=threshold,
        fixed=forecast,active=active,**rolling)
    info=dict(issue=str(START+t*DAY),seed=SEED,road=int(stations.Fwy.iloc[b]),direction=str(stations.Dir.iloc[b]),
              A=str(stations.Name.iloc[a]),B=str(stations.Name.iloc[b]),station_A=int(ids[a]),station_B=int(ids[b]),
              separation_km=km,matched_archive_origin=True)
    (BASE/'case.json').write_text(json.dumps(info,indent=2))
    print(info)
    print(pd.DataFrame({k:np.round(np.array(v)[:,b],1) for k,v in dict(actual=truth,threshold=threshold,**rolling).items()},index=START+slots*DAY))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('project',type=Path);run(p.parse_args().project.resolve())

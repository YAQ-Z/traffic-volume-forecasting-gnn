"""Matched graph control: keep the author's graph but permute its station assignments."""
import json
import time
import numpy as np
import pandas as pd
import torch

from s04_flow_panel import ROOT, OUT, YEARS
from s04_flow_forecast import SEED, read_rows, normalize, train_neural, metrics


def main():
    torch.set_num_threads(3)
    author = np.load(ROOT/'results/s04_core_inventory_2023/author_graph_2023.npz')
    ids = author['station_ids']
    perm = np.random.default_rng(SEED+1).permutation(len(ids))
    adj = np.ascontiguousarray(author['adjacency'][np.ix_(perm,perm)])
    np.save(OUT/'control_permutation.npy',perm)
    assert np.array_equal(adj,adj.T) and not adj.diagonal().any()
    for year in YEARS:
        folder = OUT/str(year)
        local = np.load(folder/'local.npy',mmap_mode='r')
        dst = np.lib.format.open_memmap(folder/'shuffled_neighbor.npy',mode='w+',dtype='float32',shape=local.shape)
        for lo in range(0,len(local),32):
            block = local[lo:lo+32].transpose(0,2,1)
            flat = np.ascontiguousarray(block.reshape(-1,len(ids)))
            weight = np.isfinite(flat).astype(np.float32) @ adj
            value = np.nan_to_num(flat) @ adj
            agg = np.divide(value,weight,out=np.full_like(value,np.nan),where=weight>0)
            dst[lo:lo+32] = agg.reshape(block.shape).transpose(0,2,1)
        dst.flush()
    rows = read_rows('shuffled_neighbor')
    mu,sd = normalize(rows,len(ids),'shuffled_scalers')
    t = time.monotonic()
    predict = train_neural(rows['train'],rows['val'],mu,sd,True,'ShuffledGraphLSTM')
    duration = time.monotonic()-t
    records=[]
    for split in ('val','2024','2025'):
        p = predict(rows[split])
        assert np.isfinite(p).all()
        np.save(OUT/('ShuffledGraphLSTM_'+split+'.npy'),p)
        records.append(dict(model='ShuffledGraphLSTM',split=split,fit_seconds=duration,**metrics(rows[split].y,p)))
    y = np.concatenate([rows[s].y for s in ('2024','2025')])
    p = np.concatenate([np.load(OUT/('ShuffledGraphLSTM_'+s+'.npy')) for s in ('2024','2025')])
    records.append(dict(model='ShuffledGraphLSTM',split='test',fit_seconds=duration,**metrics(y,p)))
    pd.DataFrame(records).to_csv(OUT/'graph_control_scores.csv',index=False)
    print(records,flush=True)


if __name__=='__main__':
    main()

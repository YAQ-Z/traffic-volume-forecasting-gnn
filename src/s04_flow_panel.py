"""Build shared, time-stratified, one-step S04 flow windows on the author's graph."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
from s04_data import quality

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/s04_flow_forecast_v1'
YEARS = range(2021, 2026)
HISTORY = 8
VAL = np.datetime64('2023-07-01')
TEST = np.datetime64('2024-01-01')


def annual(year, ids, adjacency):
    path = ROOT / f'pems04/pems04_{year}_flow.csv'
    available = set(pd.read_csv(path, nrows=0))
    cols = [str(i) for i in ids if str(i) in available]
    positions = np.flatnonzero(np.isin(ids.astype(str), cols))
    start = pd.Timestamp(year, 1, 1)
    end = pd.Timestamp(year + 1, 1, 1)
    slots = (end - start).days * 96
    quarter = np.full((slots, len(ids)), np.nan, np.float32)
    index = pd.date_range(start, end, freq='5min', inclusive='left')
    tail = np.empty((0, len(cols)), np.float32)
    offset = 0
    # Annual release has one row per grid tick. Fail on grid or ordering changes.
    for chunk in pd.read_csv(path, usecols=['Timestamp'] + cols, dtype={c:'float32' for c in cols},
                             chunksize=1440):
        size = len(chunk)
        assert size % 3 == 0
        assert np.array_equal(pd.to_datetime(chunk.Timestamp).values, index[offset:offset + size].values)
        raw = chunk[cols].to_numpy(dtype=np.float32)
        joined = np.concatenate([tail, raw])
        valid = quality(joined)[0][-size:]
        tail = joined[-11:].copy()
        v = np.where(valid, raw, np.nan).reshape(-1, 3, len(cols)).sum(1)
        quarter[offset//3:(offset + size)//3, positions] = v
        offset += size
    assert offset == slots * 3
    rng = np.random.default_rng(670000 + year)
    target = []
    for day in range(slots // 96):
        date = start + pd.Timedelta(days=day)
        count = 4 if date < pd.Timestamp(VAL) else 8
        for block in np.array_split(np.arange(96), count):
            candidates = block[day * 96 + block >= HISTORY]
            if candidates.size:
                target.append(day * 96 + rng.choice(candidates))
    target = np.array(target)
    past = target[:, None] + np.arange(-HISTORY, 0)
    unique, lookup = np.unique(past, return_inverse=True)
    region = np.empty((len(unique), len(ids)), np.float32)
    for i in range(0, len(unique), 256):
        flows = quarter[unique[i:i+256]]
        valid = np.isfinite(flows)
        weights = valid.astype(np.float32) @ adjacency
        weighted = np.nan_to_num(flows) @ adjacency
        region[i:i+len(flows)] = np.divide(weighted, weights, out=np.full_like(weighted, np.nan),
                                             where=weights > 0)
    local = quarter[past].transpose(0, 2, 1)
    graph = region[lookup.reshape(past.shape)].transpose(0, 2, 1)
    labels = quarter[target]
    ok = np.isfinite(local).all(2) & np.isfinite(labels)
    # Store interval start as split key. Forecast is issued exactly at that start.
    times = (start.to_datetime64().astype('datetime64[m]') + target * np.timedelta64(15,'m'))
    dest = OUT / str(year)
    dest.mkdir(exist_ok=True)
    for name, a in [('local',local), ('neighbor',graph), ('target',labels), ('eligible',ok), ('times',times)]:
        np.save(dest / name, a)
    info = dict(year=year, available_columns=len(cols), quarter_slots=slots, origins=len(times),
                eligible=int(ok.sum()), eligible_stations=int(ok.any(0).sum()),
                timestamp_first=str(times[0]), timestamp_last=str(times[-1]))
    (dest / 'summary.json').write_text(json.dumps(info, indent=2))
    print(info, flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    source = np.load(ROOT / 'results/s04_core_inventory_2023/author_graph_2023.npz')
    ids = source['station_ids']
    a = np.ascontiguousarray(source['adjacency'], dtype=np.float32)
    assert np.array_equal(a, a.T) and (a >= 0).all() and not a.diagonal().any()
    np.save(OUT / 'station_ids', ids)
    for year in YEARS:
        if not (OUT / str(year) / 'summary.json').exists():
            annual(year, ids, a)


if __name__ == '__main__':
    main()

"""AI-generated S04 exploratory preparation; source files are never modified."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT
OUT = ROOT / 'data/processed/s04_ab'
START = '2023-01-01'
TRAIN_END = '2023-03-01'
VAL_END = '2023-04-01'
END = '2023-05-01'


def distances(latlon, other=None):
    a = np.radians(np.asarray(latlon, dtype=float))
    b = a if other is None else np.radians(np.asarray(other, dtype=float))
    delta = a[:, None] - b[None]
    hav = np.sin(delta[..., 0]/2)**2 + np.cos(a[:, None, 0])*np.cos(b[None, :, 0])*np.sin(delta[..., 1]/2)**2
    return (6371*2*np.arcsin(np.sqrt(np.clip(hav, 0, 1)))).astype('float32')


def quality(values, accept_zero=False):
    """Causal constant-run flag, never retrospectively masks earlier samples."""
    valid = np.isfinite(values) & (values >= 0 if accept_zero else values > 0)
    run = np.ones(values.shape[1], dtype=np.int32)
    frozen = np.zeros(values.shape, dtype=bool)
    for t in range(1, len(values)):
        same = np.isfinite(values[t]) & (values[t] == values[t-1])
        run = np.where(same, run+1, 1)
        frozen[t] = run >= 12
    return valid & ~frozen, frozen


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT/'series.npz'
    if dest.exists():
        return dest
    coords_path = SOURCE/'coordinates_PEMS04.csv.gz'
    coords = pd.read_csv(coords_path)
    coords = coords.loc[coords.year.eq(2023)].copy()
    coords = coords.loc[coords.dated_lat.notna() & coords.dated_lon.notna()]
    assert (pd.to_datetime(coords.dated_snapshot) <= pd.Timestamp(START)).all()
    coords['anchor_km'] = distances(coords[['dated_lat', 'dated_lon']], [[37.36, -121.90]])[:, 0]
    coords = coords.sort_values(['anchor_km', 'sensor_id']).head(512)
    ids = coords.sensor_id.astype(str).tolist()
    path = SOURCE/'pems04/pems04_2023_flow.csv'
    with path.open() as f:
        header = next(csv.reader(f))
    assert set(ids).issubset(header)
    pieces = []
    for chunk in pd.read_csv(path, usecols=['Timestamp']+ids, dtype={s:'float32' for s in ids}, chunksize=4096):
        chunk['Timestamp'] = pd.to_datetime(chunk.Timestamp)
        pieces.append(chunk.loc[chunk.Timestamp.lt(END)])
        if chunk.Timestamp.iloc[-1] >= pd.Timestamp(END):
            break
    frame = pd.concat(pieces, ignore_index=True).set_index('Timestamp')
    duplicates = int(frame.index.duplicated().sum())
    if duplicates:
        raise ValueError(f'Duplicate timestamps: {duplicates}; resolve before use')
    expected = pd.date_range(START, END, freq='5min', inclusive='left')
    missing_times = len(expected.difference(frame.index))
    frame = frame.reindex(expected)[ids]
    x = frame.to_numpy(dtype='float32')
    valid, frozen = quality(x)
    train = expected < pd.Timestamp(TRAIN_END)
    coverage = valid[train].mean(0)
    keep = np.flatnonzero(coverage >= .90)[:128]
    if len(keep) < 64:
        raise ValueError(f'Only {len(keep)} eligible nodes; inspect quality before changing protocol')
    nodes = coords.iloc[keep].copy()
    nodes['train_proxy_coverage'] = coverage[keep]
    nodes.to_csv(OUT/'nodes.csv', index=False)
    x, valid, frozen = x[:, keep], valid[:, keep], frozen[:, keep]
    relaxed, _ = quality(x, True)
    splits = {}
    for name, a, b in [('train',START,TRAIN_END),('validation',TRAIN_END,VAL_END),('development',VAL_END,END)]:
        m = (expected >= a) & (expected < b)
        splits[name] = dict(slots=int(m.sum()), positive_proxy_coverage=float(valid[m].mean()),
            zero_retaining_proxy_coverage=float(relaxed[m].mean()), zero_fraction=float((x[m]==0).mean()),
            nonfinite_fraction=float((~np.isfinite(x[m])).mean()), constant_run_flag_fraction=float(frozen[m].mean()))
    audit = dict(source=str(path), source_bytes=path.stat().st_size, coordinates=str(coords_path),
        coordinate_sha256=hashlib.sha256(coords_path.read_bytes()).hexdigest(),
        interval=[START,END], train_end=TRAIN_END, val_end=VAL_END, missing_timestamps=missing_times,
        duplicate_timestamps=duplicates, candidates=512, eligible_candidates=int((coverage>=.90).sum()),
        selected_nodes=len(keep), anchor=[37.36,-121.90], max_anchor_km=float(nodes.anchor_km.max()),
        split_quality=splits, limitations=['No source observed mask; proxy is not verified sensor quality.',
        'Upstream filling may remain; these are author-processed annual CSVs.',
        'Naive timestamps preserved, timezone/DST not resolved.', 'Boundary/subset omits external neighbors.'])
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
    np.savez_compressed(dest, values=x, valid=valid, relaxed_valid=relaxed, times=expected.to_numpy(),
                        ids=nodes.sensor_id.to_numpy(), coords=nodes[['dated_lat','dated_lon']].to_numpy())
    print(json.dumps(audit,indent=2), flush=True)
    return dest


if __name__ == '__main__':
    prepare()

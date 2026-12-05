"""Materialize the 2023 15-minute S04 panel on endpoints of accepted directed edges."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from s04_data import ROOT, quality


def prepare():
    parent = ROOT / 'data/processed'
    destination = parent / 's04_directed_2023'
    if destination.exists():
        raise FileExistsError(destination)
    core = pd.read_csv(ROOT/'results/s04_core_inventory_2023/stations.csv').query('core').set_index('ID')
    edges = pd.read_csv(ROOT/'results/s04_signed_corridors_v1/directed_edges.csv')
    assert not edges.duplicated(['source','target']).any() and edges.source.ne(edges.target).all()
    assert edges.reason.eq('accepted').all()
    ids = np.union1d(edges.source, edges.target)
    nodes = core.loc[ids].copy()
    nodes['in_degree'] = edges.target.value_counts().reindex(ids, fill_value=0)
    nodes['out_degree'] = edges.source.value_counts().reindex(ids, fill_value=0)
    assert (nodes.in_degree + nodes.out_degree).gt(0).all()
    assert nodes.in_degree.sum() == nodes.out_degree.sum() == len(edges)
    nodes['column_index'] = np.arange(len(ids))
    edges = edges.drop(columns=['a','b','reason'])
    edges['source_index'] = nodes.index.get_indexer(edges.source)
    edges['target_index'] = nodes.index.get_indexer(edges.target)
    adjacency = csr_matrix((np.ones(len(edges)),(edges.source_index, edges.target_index)),shape=(len(ids),len(ids)))
    count, labels = connected_components(adjacency, directed=True, connection='weak')
    nodes['component'] = labels
    starts = pd.date_range('2023-01-01','2024-01-01',freq='15min',inclusive='left')
    values = np.empty((len(starts),len(ids)),dtype='float32')
    cols = [str(i) for i in ids]
    tail = None
    pos = 0
    for frame in pd.read_csv(ROOT/'pems04/pems04_2023_flow.csv',usecols=['Timestamp',*cols],
                             dtype={c:'float32' for c in cols},chunksize=1152):
        raw_times = pd.DatetimeIndex(pd.to_datetime(frame.pop('Timestamp')))
        assert raw_times.equals(pd.date_range(starts[pos],periods=len(frame),freq='5min'))
        raw = frame[cols].to_numpy()
        context = raw if tail is None else np.vstack([tail,raw])
        valid = quality(context)[0][-len(raw):].reshape(-1,3,len(ids)).all(1)
        flow = raw.reshape(-1,3,len(ids)).sum(1)
        values[pos:pos+len(flow)] = np.where(valid,flow,np.nan)
        tail = raw[-11:].copy()
        pos += len(flow)
    assert pos == len(starts)
    valid = np.isfinite(values)
    splits = {}
    for split, mask in [('train',starts.month<=6),('validation',(starts.month>=7)&(starts.month<=8)),
                        ('evaluation',starts.month>=9),('year',np.ones(len(starts),bool))]:
        counts = valid[mask].sum(0)
        rates = counts / mask.sum()
        nodes[split+'_coverage'] = rates
        splits[split] = dict(time_bins=int(mask.sum()),valid_station_bins=int(counts.sum()),
            coverage=float(rates.mean()),stations_with_data=int((counts>0).sum()),
            stations_ge90=int((rates>=.90).sum()),stations_below50=int((rates<.5).sum()))
    np.testing.assert_allclose(nodes.train_coverage,nodes.coverage,atol=1e-12)
    audit = dict(nodes=len(nodes),edges=len(edges),removed=len(core)-len(nodes),
        directions=nodes.Dir.value_counts().to_dict(), types=nodes.Type.value_counts().to_dict(),
        route_count=nodes.Fwy.nunique(),weak_components=count,largest_weak_component=int(np.bincount(labels).max()),
        only_in=int(nodes.out_degree.eq(0).sum()),only_out=int(nodes.in_degree.eq(0).sum()),
        both=int((nodes.out_degree.gt(0)&nodes.in_degree.gt(0)).sum()),splits=splits,
        timestamp='Interval end, source timestamps without timezone, flow in vehicles per 15 minutes; invalid bins are NaN.')
    with TemporaryDirectory(dir=parent) as tmp:
        stage=Path(tmp)/'panel';stage.mkdir()
        nodes.to_csv(stage/'stations.csv')
        edges.to_csv(stage/'directed_edges.csv',index=False)
        np.savez_compressed(stage/'flow_15min.npz',flow=values,valid=valid,station_ids=ids,
                            interval_end=(starts+pd.Timedelta(minutes=15)).to_numpy())
        (stage/'summary.json').write_text(json.dumps(audit,indent=2))
        with np.load(stage/'flow_15min.npz') as saved:
            np.testing.assert_array_equal(saved['station_ids'],nodes.index.to_numpy())
            np.testing.assert_array_equal(saved['flow'],values)
            np.testing.assert_array_equal(saved['valid'],valid)
        stage.rename(destination)
    print(json.dumps(audit,indent=2))

if __name__=='__main__':
    prepare()

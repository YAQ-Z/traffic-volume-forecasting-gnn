"""Convert US Census 2024 public basemaps to compact plotting geometry (requires pyshp)."""
import argparse
from pathlib import Path
import numpy as np
import shapefile

def extract(counties, roads, local_roads, dest):
    dest.mkdir(parents=True, exist_ok=True)
    layers = {'land': [], 'roads': [], 'local_roads': []}
    with shapefile.Reader(str(counties)) as reader:
        for entry in reader.iterShapeRecords():
            if entry.record.STATEFP == '06':
                # Shapefile outer rings are clockwise; the coastal land polygons form the basemap.
                layers['land'].extend(entry.shape.points[a:b] for a,b in zip(entry.shape.parts, list(entry.shape.parts[1:])+[len(entry.shape.points)]))
    with shapefile.Reader(str(roads)) as reader:
        for entry in reader.iterShapeRecords(bbox=(-123.4,36.7,-121.0,39.1)):
            if entry.record.MTFCC in ('S1100','S1200'):
                layers['roads'].extend(entry.shape.points[a:b] for a,b in zip(entry.shape.parts,list(entry.shape.parts[1:])+[len(entry.shape.points)]))
    with shapefile.Reader(str(local_roads)) as reader:
        for entry in reader.iterShapeRecords(bbox=(-122.8,38.29,-122.65,38.44)):
            layers['local_roads'].extend(entry.shape.points[a:b] for a,b in zip(entry.shape.parts,list(entry.shape.parts[1:])+[len(entry.shape.points)]))
    for k,parts in layers.items():
        np.savez_compressed(dest/(k+'.npz'),coords=np.vstack(parts).astype('float32'),cuts=np.cumsum([len(p) for p in parts])[:-1])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('counties');p.add_argument('roads');p.add_argument('local_roads')
    a=p.parse_args();extract(a.counties,a.roads,a.local_roads,Path(__file__).parent/'maps')

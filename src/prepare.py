"""Rebuild aggregates from original five-minute data; never turn gaps into zero."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def aggregate(frame, frequency, expected):
    counts = frame.resample(frequency).count()
    totals = frame.resample(frequency).sum(min_count=expected)
    positive = (frame > 0).resample(frequency).sum()
    complete = counts.eq(expected) & totals.ge(0)
    # Conservative sensitivity policy: zero is ambiguous, NOT confirmed failure.
    strict = complete & positive.eq(expected)
    return totals, complete, strict


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archive', type=Path, required=True)
    args = p.parse_args()
    raw = ROOT / 'data/raw/pems05.zip'
    raw.parent.mkdir(parents=True, exist_ok=True)
    out = ROOT / 'data/processed'
    out.mkdir(parents=True, exist_ok=True)
    if args.archive.resolve() != raw.resolve():
        if not raw.exists():
            shutil.copyfile(args.archive, raw)
        elif hashlib.sha256(raw.read_bytes()).digest() != hashlib.sha256(args.archive.read_bytes()).digest():
            raise ValueError('Existing raw archive differs; refusing overwrite')
    with zipfile.ZipFile(raw) as z:
        name = 'pems05_all_common_flow.csv'
        with z.open(name) as f:
            columns = pd.read_csv(f, nrows=0).columns
        with z.open(name) as f:
            df = pd.read_csv(f, dtype={c: 'float32' for c in columns[1:]}, parse_dates=['date'])
    before = len(df)
    duplicates = df[df.date.duplicated(keep=False)]
    if len(duplicates):
        if duplicates.groupby('date').nunique().gt(1).any().any():
            raise ValueError('Conflicting duplicate timestamps need manual review')
    backwards = int((df.date.diff().dt.total_seconds() < 0).sum())
    df = df.drop_duplicates('date').sort_values('date').set_index('date')
    if (df.index.minute % 5 != 0).any() or (df.index.second != 0).any():
        raise ValueError('Off-grid timestamps need review')
    negative = int((df < 0).sum().sum())
    df = df.mask(df < 0)
    report = dict(raw_rows=before, duplicate_rows_removed=before-len(df), backwards_jumps=backwards,
                  negative_cells=negative, nodes=len(df.columns), start=str(df.index[0]), end=str(df.index[-1]),
                  source='https://media.githubusercontent.com/media/cruiseresearchgroup/XXLTraffic/main/data/pems05.zip',
                  sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                  policy='Primary strict mask requires every constituent measurement present and positive; '
                         'this excludes real zeros too. Complete-only mask retained for sensitivity. '
                         'No timezone conversion; source timestamps are naive.')
    for freq, expected, tag in [('1h',12,'hourly'),('1D',288,'daily')]:
        total, complete, strict = aggregate(df, freq, expected)
        np.savez_compressed(out/f'{tag}.npz', values=total.to_numpy(np.float32),
                            valid=strict.to_numpy(), complete=complete.to_numpy(),
                            times=total.index.to_numpy(dtype='datetime64[ns]'),
                            sensors=np.array(total.columns,dtype=str))
        report[tag] = dict(rows=len(total), complete_fraction=float(complete.to_numpy().mean()),
                           strict_fraction=float(strict.to_numpy().mean()),
                           all_nodes_invalid_rows=int((~strict.any(axis=1)).sum()))
        print(tag,report[tag],flush=True)
    (out/'quality.json').write_text(json.dumps(report,indent=2))
    print('Saved cleaned arrays and quality audit',flush=True)


if __name__ == '__main__':
    main()

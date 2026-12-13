import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import haversine_distances

from full_common import (
    END,
    PROJECT,
    START,
    TEST,
    VAL,
    C,
    R,
    create,
    ensure_run_dirs,
    slot,
)
from s04_long_panel import quarters


def roster():
    year = 2022
    ids = np.array(
        sorted(
            int(c)
            for c in pd.read_csv(PROJECT / "pems04/pems04_2022_flow.csv", nrows=0)
            if c != "Timestamp"
        )
    )
    q = quarters(year, ids, PROJECT)
    meta = (
        pd.read_csv(
            PROJECT / "metadata_snapshots/d04/d04_text_meta_2022_12_13.txt", sep="\t"
        )
        .set_index("ID")
        .reindex(ids)
    )
    meta["coverage"] = np.isfinite(q[: 181 * 96]).mean(axis=0)
    mapped = meta.Latitude.between(32, 43) & meta.Longitude.between(-125, -113)
    good = meta[
        (meta.coverage >= 0.90)
        & mapped
        & meta.Dir.isin(list("NSEW"))
        & meta.Fwy.notna()
        & meta.Abs_PM.notna()
    ]
    main = good[good.Type.eq("ML")].copy()
    main["mile_bin"] = np.floor(main.Abs_PM)
    main = main.sort_values(
        ["coverage", "Lanes", "ID"], ascending=[False, False, True]
    ).drop_duplicates(["Fwy", "Dir", "mile_bin"])
    core = good.loc[
        main.index.union(good.index[good.Type.isin(["OR", "FR", "FF", "HV"])])
    ].sort_index()
    core.to_csv(R / "stations.csv")
    coords = meta.loc[mapped, ["Latitude", "Longitude"]]
    distances = haversine_distances(np.radians(coords)) * 6371
    sigma = distances[distances > 0].std()
    idx = coords.index.get_indexer(core.index)
    geo = np.exp(-((distances[np.ix_(idx, idx)] / sigma) ** 2))
    geo[geo < 0.1] = 0
    np.fill_diagonal(geo, 0)
    np.save(C / "geo.npy", geo.astype("float32"))
    print(
        "Frozen 2022 roster:",
        len(core),
        "stations. Geographic kernel sigma",
        sigma,
        flush=True,
    )
    return core.index.to_numpy(), q[:, np.searchsorted(ids, core.index)]


def main():
    ensure_run_dirs()
    if (C / "prepared").exists():
        return
    ids, q22 = roster()
    n = len(ids)
    a = create("raw", (END, n), "float32")
    for y in range(2015, 2026):
        q = q22 if y == 2022 else quarters(y, ids, PROJECT)
        lo = max(0, slot(f"{y}-01-01"))
        hi = slot(str(y + 1))
        a[lo:hi] = q[-(hi - lo) :]
        a.flush()
        print("Read raw", y, flush=True)
    # Population statistics of training observations only.
    sums = np.zeros(n)
    ss = np.zeros(n)
    cnt = np.zeros(n)
    for lo in range(START, VAL, 1024):
        x = a[lo : min(VAL, lo + 1024)].astype("float64")
        sums += np.nansum(x, 0)
        ss += np.nansum(x * x, 0)
        cnt += np.isfinite(x).sum(0)
    assert (cnt > 0).all()
    mu = (sums / cnt).astype("float32")
    sd = np.sqrt(ss / cnt - (sums / cnt) ** 2).astype("float32")
    assert np.all(sd >= 1)
    np.savez(R / "scales.npz", mu=mu, sd=sd, ids=ids)
    z = create("z", (n, END), "float32")
    v = create("valid", (n, END), "uint8")
    known = create("known", (END, n), "uint8")
    mask = create("mask", (END, n), "uint8")
    for lo in range(0, END, 2048):
        hi = min(END, lo + 2048)
        left = max(0, lo - 8)
        xx = a[left:hi]
        ok = np.isfinite(xx)
        z[:, lo:hi] = np.where(ok, (xx - mu) / sd, 0)[lo - left :].T
        v[:, lo:hi] = ok[lo - left :].T
        cs = np.vstack([np.zeros(n, "int32"), ok.cumsum(0, dtype="int32")])
        t = np.arange(lo - left, hi - left)
        kn = cs[t] - cs[np.maximum(0, t - 8)] == 8
        known[lo:hi] = kn
        mask[lo:hi] = kn & ok[lo - left :]
    for x in (z, v, known, mask):
        x.flush()
    print(
        "Rows train/val/test",
        *[int(mask[l:h].sum()) for l, h in [(START, VAL), (VAL, TEST), (TEST, END)]],
        flush=True,
    )
    (C / "prepared").touch()


if __name__ == "__main__":
    main()

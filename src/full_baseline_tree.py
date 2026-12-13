"""Stochastic histogram boosting with complete row coverage in each 25-tree pass."""

import time

import joblib
import numpy as np
from sklearn.ensemble._hist_gradient_boosting.binning import _BinMapper
from sklearn.ensemble._hist_gradient_boosting.grower import TreeGrower

from full_common import END, START, TEST, VAL, C, R, create, load
from full_features import blocks
from full_train import streamed_reader

FOLDER = R / "all_baselines"
COLS = np.r_[0:21, 45:69, 185:241, 271:273]
THREADS = 6


def run():
    feature = streamed_reader()
    mask = load("mask")
    raw = load("raw")
    sc = np.load(R / "scales.npz")
    n = len(sc["ids"])
    train = blocks(START, VAL)
    N = int(mask[START:VAL].sum())
    rng = np.random.default_rng(670)

    def read(ab):
        t, end = ab
        # The station coordinate is preserved explicitly when applying the shared mask.
        f = feature(ab, n)
        rr, nn = np.nonzero(mask[t:end])
        return np.ascontiguousarray(f[nn, rr][:, COLS]), rr, nn

    if not (C / "tree_binned_done").exists():
        pos = 0
        sample = []
        for j in rng.choice(len(train), 256, replace=False):
            x, _, _ = read(train[j])
            if len(x):
                sample.append(x[rng.choice(len(x), min(790, len(x)), replace=False)])
        data = np.concatenate(sample)
        data = data[rng.permutation(len(data))[:200000]]
        mapper = _BinMapper(n_bins=128, random_state=670, n_threads=THREADS).fit(data)
        # Every feature was stored in float16 by the original feature encoder.
        # Precompute its exact sklearn bin for every possible finite bit pattern.
        all_values = np.arange(65536, dtype="uint16").view("float16").astype("float64")
        lut = np.stack(
            [
                np.searchsorted(q, all_values, side="left")
                for q in mapper.bin_thresholds_
            ]
        ).astype("uint8")
        lut[:, np.isnan(all_values)] = mapper.missing_values_bin_idx_

        def encode(x):
            return lut[np.arange(len(COLS)), x.view("uint16")]

        np.testing.assert_array_equal(
            encode(data[:1000]), mapper.transform(data[:1000])
        )
        joblib.dump((mapper, lut), FOLDER / "tree_bins.joblib")
        X = np.lib.format.open_memmap(
            C / "tree_train_bins.npy",
            mode="w+",
            dtype="uint8",
            shape=(N, len(COLS)),
            fortran_order=True,
        )
        y = create("tree_y", (N,), "float32")
        for j, ab in enumerate(train):
            x, rr, nn = read(ab)
            end = pos + len(x)
            X[pos:end] = encode(x)
            y[pos:end] = (raw[ab[0] + rr, nn] - sc["mu"][nn]) / sc["sd"][nn]
            pos = end
            if j % 300 == 0:
                print("Binned train block", j, flush=True)
        assert pos == N
        X.flush()
        y.flush()
        (C / "tree_binned_done").touch()
    mapper, lut = joblib.load(FOLDER / "tree_bins.joblib")
    X = load("tree_train_bins")
    y = load("tree_y")
    assert X.shape == (N, len(COLS)) and X.flags.f_contiguous
    # Disjoint interleaved chronological chunks provide every training row exactly once per pass.
    # Shuffle chunk assignments across the entire training era before making the 25 fixed batches.
    chunk_size = 65536
    parts = np.array_split(
        np.random.default_rng(670).permutation((N + chunk_size - 1) // chunk_size), 25
    )
    batches = [
        [
            slice(int(k) * chunk_size, min((int(k) + 1) * chunk_size, N))
            for k in sorted(part)
        ]
        for part in parts
    ]
    sizes = [sum(sl.stop - sl.start for sl in group) for group in batches]
    assert sum(sizes) == N
    order = [
        int(i)
        for epoch in range(4)
        for i in np.random.default_rng(670 + epoch).permutation(25)
    ]
    out = FOLDER / "histgb_stochastic.joblib"
    baseline = float(y.mean(dtype="float64"))
    trees = []
    if out.exists():
        prev, trees = joblib.load(out)
        assert baseline == prev
    total_used = sum(sizes[group] for group in order[: len(trees)])
    hessian = np.ones(1, "float32")
    for k in range(len(trees), 100):
        begin = time.monotonic()
        group = order[k]
        size = sizes[group]
        xb = np.empty((size, len(COLS)), dtype="uint8", order="F")
        yb = np.empty(size, "float32")
        pos = 0
        for sl in batches[group]:
            end = pos + sl.stop - sl.start
            xb[pos:end] = X[sl]
            yb[pos:end] = y[sl]
            pos = end
        assert pos == size
        # Evaluate earlier ensemble members using row-major blocks for the prediction kernel.
        gradient = np.empty(size, "float32")
        for start in range(0, size, 131072):
            batch = np.ascontiguousarray(xb[start : start + 131072])
            estimate = np.full(len(batch), baseline)
            for old in trees:
                estimate += old.predict_binned(batch, 127, THREADS)
            gradient[start : start + len(batch)] = (
                estimate - yb[start : start + len(batch)]
            )
        grow = TreeGrower(
            xb,
            gradient,
            hessian,
            n_bins=128,
            n_bins_non_missing=mapper.n_bins_non_missing_,
            has_missing_values=np.zeros(len(COLS), "uint8"),
            max_leaf_nodes=31,
            min_samples_leaf=50,
            shrinkage=0.1,
            n_threads=THREADS,
        )
        grow.grow()
        trees.append(grow.make_predictor(mapper.bin_thresholds_))
        del grow, xb, gradient, yb
        total_used += size
        if (k + 1) % 25 == 0:
            assert total_used == N * ((k + 1) // 25)
        tmp = out.with_suffix(".tmp")
        joblib.dump((baseline, trees), tmp)
        tmp.replace(out)
        print(
            "HistGB tree",
            k + 1,
            "of 100, rows",
            size,
            "seconds",
            round(time.monotonic() - begin, 1),
            flush=True,
        )
    arr = create("histgb_prediction", (END - VAL, n), "float32")
    arr[:] = np.nan
    for ab in blocks(VAL, TEST) + blocks(TEST, END):
        x, rr, nn = read(ab)
        if not len(x):
            continue
        bins = lut[np.arange(len(COLS)), x.view("uint16")]
        p = np.full(len(x), baseline)
        for tree in trees:
            p += tree.predict_binned(bins, 127, THREADS)
        arr[ab[0] - VAL + rr, nn] = np.maximum(0, p * sc["sd"][nn] + sc["mu"][nn])
    arr.flush()
    (C / "histgb_done").touch()
    print("HistGB done", flush=True)


if __name__ == "__main__":
    run()

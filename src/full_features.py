import ctypes as ct
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from full_common import END, START, TEST, VAL, C, H, create, load

BLOCK = 128


def blocks(a, b):
    return [(t, min(t + BLOCK, b)) for t in range(a, b, BLOCK)]


def path(t):
    return C / "blocks" / f"{t}.lz4"


compression = ct.CDLL("/usr/lib/libcompression.dylib")


def codec(name):
    f = getattr(compression, name)
    f.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_void_p,
        ct.c_size_t,
        ct.c_void_p,
        ct.c_uint32,
    ]
    f.restype = ct.c_size_t
    return f


encode = codec("compression_encode_buffer")
decode = codec("compression_decode_buffer")


def read_block(ab, n):
    s, e = ab
    data = path(s).read_bytes()
    f = np.empty((n, e - s, 302), "float16")
    size = f.nbytes
    got = decode(f.ctypes.data, size, data, len(data), None, 0x100)
    if got != size:
        raise IOError(f"incomplete feature block {s}")
    return f


def native_encoder():
    native = ct.CDLL(str(C / "encode.dylib")).encode
    native.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
        ct.c_int,
    ]
    native.restype = None
    return native


def main():
    from s04_weekly_messages import DAY_LAGS, summaries

    (C / "blocks").mkdir(exist_ok=True)
    z = load("z")
    v = load("valid")
    n, T = z.shape
    native = native_encoder()
    resume_edges = (C / "edge_features.npy").exists()
    edge = (
        create("edge_features", (VAL - START, n, 3), "float16")
        if not resume_edges
        else np.load(C / "edge_features.npy", mmap_mode="r+")
    )

    def write(ab, f):
        lo, hi = ab
        size = f.nbytes
        buf = ct.create_string_buffer(size + size // 16 + 1024)
        count = encode(buf, len(buf), f.ctypes.data, size, None, 0x100)
        if not count:
            raise IOError("LZ4 encode")
        tmp = path(lo).with_suffix(".tmp")
        with tmp.open("wb") as h:
            h.write(memoryview(buf)[:count])
        tmp.replace(path(lo))

    def verify(f, lo):
        # Independently rebuild the 273 features and 29 graph distances, including missing stations.
        for n in range(0, len(f), 31):
            for b in [0, len(f[n]) // 2]:
                s = lo + b
                h = np.array(z[n, s - H : s])
                offset = -96 * DAY_LAGS[:, None] + np.arange(-8, 4)
                w = z[n, s + offset][None]
                valid = v[n, s + offset].all(-1)[None]
                recent = h[-8:][None]
                dist = ((w[:, :, :8] - recent[:, None]) ** 2).mean(-1)
                fb = np.column_stack([recent, np.repeat(recent[:, -1:], 4, axis=1)])
                week = valid & (DAY_LAGS % 7 == 0)[None, :]
                avg = summaries(w, week, dist * 0, fb)
                sim = summaries(w, valid, dist / 0.04, avg)
                ws = summaries(w, week, dist / 0.08, avg)
                profiles = h.reshape(30, 8, 12).mean(-1)
                profile = np.concatenate(
                    [profiles[np.arange(30, 0, -1) % 7 == k].mean(0) for k in range(7)]
                )
                per = np.stack(
                    [w[:, :, 7], w[:, :, 8], w[:, :, 9], w[:, :, 8] - w[:, :, 7]], -1
                )
                ref = np.r_[
                    recent.ravel(),
                    avg.ravel(),
                    sim[0, 8],
                    sim.ravel(),
                    ws.ravel(),
                    h[-24:],
                    per.ravel(),
                    profile,
                    v[n, s - H : s].reshape(30, 96).mean(1),
                    week.sum() / 4,
                    valid.mean(),
                    np.where(
                        valid & v[n, s - 8 : s].all(), np.minimum(dist, 100), -1
                    ).ravel(),
                ]
                np.testing.assert_allclose(
                    f[n, b].astype("float32"), ref, atol=0.004, rtol=0.001
                )

    pending = []
    begin = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j, ab in enumerate(
            blocks(START, VAL) + blocks(VAL, TEST) + blocks(TEST, END)
        ):
            lo, hi = ab
            if path(lo).exists() and (lo >= VAL or resume_edges):
                continue
            f = np.empty((n, hi - lo, 302), "float16")
            native(z.ctypes.data, v.ctypes.data, n, T, lo, hi - lo, f.ctypes.data, 9)
            if j == 0:
                verify(f, lo)
            if lo < VAL:
                edge[lo - START : hi - START] = f[:, :, [15, 16, 20]].transpose(1, 0, 2)
            pending.append(pool.submit(write, ab, f))
            if len(pending) >= 5:
                pending.pop(0).result()
            if j % 100 == 0:
                print(
                    "Feature blocks",
                    j,
                    "seconds",
                    round(time.monotonic() - begin, 1),
                    flush=True,
                )
            if hi == VAL:
                for future in pending:
                    future.result()
                edge.flush()
                (C / "train_features").touch()
        for future in pending:
            future.result()
    edge.flush()
    (C / "train_features").touch()
    (C / "features_done").touch()


if __name__ == "__main__":
    main()

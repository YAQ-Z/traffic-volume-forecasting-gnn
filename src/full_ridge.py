"""Full monthly ridge, with exact normal equations for overlapping lag windows."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import irfft, next_fast_len, rfft
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import ssyrk
from scipy.signal import oaconvolve

from full_common import END, START, VAL, C, H, R, create, load


def counts(v):
    cs = np.r_[np.int64(0), np.cumsum(v, dtype="int64")]
    i = np.arange(1, len(cs))
    return ((cs[i] - cs[np.maximum(0, i - 96)]) / 96.0).astype("float32")


def auxiliary(count, hist, start, end):
    t = np.arange(start, end)
    return np.column_stack(
        [count[t - 1 - 96 * i] for i in reversed(range(hist // 96))]
        + [np.ones(len(t), "float32")]
    )


def equation(z, v, mask, left, right, hist):
    # Shifted lag-by-lag Gram entries differ only at eligibility transitions.
    p = hist + hist // 96 + 1
    gram = np.zeros((p, p))
    rhs = np.zeros(p)
    delta = np.zeros((hist - 1, hist - 1))
    cache = {sign: [] for sign in (1, -1)}

    def reduce(sign):
        blocks = cache[sign]
        if blocks:
            x = np.ascontiguousarray(np.concatenate(blocks))
            for k in range(0, len(x), 2048):
                delta[:] += sign * ssyrk(1.0, x[k : k + 2048].T, lower=1)
            blocks.clear()

    for node, x in enumerate(z):
        eligible = np.asarray(mask[left:right, node], dtype=bool)
        if not eligible.any():
            continue
        xv = np.asarray(x[left - hist : right])
        obs = eligible.astype("float32")
        nfft = next_fast_len(len(xv) + hist)
        xfft = rfft(xv, nfft).conj()

        def cross(signals):
            signals = np.ascontiguousarray(signals.T)
            # Signals are based at left, x is based at left-hist.
            raw = irfft(rfft(signals, nfft) * xfft, nfft)
            indices = (-np.arange(hist)) % nfft
            return raw[..., indices].T

        gram[0, :hist] += cross(obs * xv[: len(obs)])
        aux = auxiliary(counts(v[node]), hist, left, right)
        weighted = aux * obs[:, None]
        gram[:hist, hist:] += cross(weighted)
        gram[hist:, hist:] += weighted.astype("float64").T @ aux
        response = x[left:right] * obs
        rhs[:hist] += cross(response)
        rhs[hist:] += aux.astype("float64").T @ response
        transitions = np.diff(np.r_[0, eligible.astype("int8"), 0])
        windows = sliding_window_view(xv, hist - 1)
        for sign in (1, -1):
            idx = np.flatnonzero(transitions == -sign)
            if len(idx):
                cache[sign].append(windows[idx])
            if sum(len(b) for b in cache[sign]) >= 2048:
                reduce(sign)
        if (node + 1) % 100 == 0:
            print("Ridge Gram stations", node + 1, flush=True)
    for sign in cache:
        reduce(sign)
    delta += np.tril(delta, -1).T
    for i in range(1, hist):
        gram[i, i:hist] = gram[i - 1, i - 1 : hist - 1] + delta[i - 1, i - 1 :]
    gram = np.triu(gram) + np.triu(gram, 1).T
    return gram, rhs


def verify():
    rng = np.random.default_rng(8)
    n = 3
    t = 550
    h = 96
    lo = 110
    hi = 501
    z = rng.normal(size=(n, t)).astype("float32")
    v = rng.random((n, t)) > 0.15
    mask = rng.random((t, n)) > 0.16
    g, b = equation(z, v, mask, lo, hi, h)
    design = []
    target = []
    for i in range(n):
        ix = np.arange(lo, hi)[mask[lo:hi, i]]
        design.append(
            np.column_stack(
                [
                    z[i, ix[:, None] + np.arange(-h, 0)],
                    auxiliary(counts(v[i]), h, lo, hi)[mask[lo:hi, i]],
                ]
            )
        )
        target.append(z[i, ix])
    X = np.concatenate(design).astype("float64")
    y = np.concatenate(target)
    np.testing.assert_allclose(g, X.T @ X, atol=0.002)
    np.testing.assert_allclose(b, X.T @ y, atol=0.002)


def main():
    verify()
    z = load("z")
    v = load("valid")
    mask = load("mask")
    if not (R / "ridge.npz").exists():
        g, b = equation(z, v, mask, START, VAL, H)
        g.flat[:: len(g) + 1] += 1
        g[-1, -1] -= 1
        w = cho_solve(cho_factor(g), b)
        assert np.linalg.norm(g @ w - b) / np.linalg.norm(b) < 1e-8
        np.savez(R / "ridge.npz", w=w)
    w = np.load(R / "ridge.npz")["w"]
    scales = np.load(R / "scales.npz")
    mu, sd = scales["mu"], scales["sd"]
    pred = create("ridge_prediction", (END - VAL, len(mu)), "float32")
    for i, x in enumerate(z):
        seq = x[VAL - H : END]
        fit = oaconvolve(seq, w[H - 1 :: -1], mode="valid")[:-1]
        est = fit + auxiliary(counts(v[i]), H, VAL, END) @ w[H:]
        pred[:, i] = np.maximum(0, est * sd[i] + mu[i])
    pred.flush()
    (C / "ridge_done").touch()
    print("Ridge complete", flush=True)


if __name__ == "__main__":
    main()

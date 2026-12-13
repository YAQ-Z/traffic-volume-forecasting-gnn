"""Fit month-window ARIMA-family models and the station-specific panel ARX."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from full_common import END, START, VAL, C, H, R, create, load
from full_ridge import auxiliary, cho_factor, cho_solve, counts, equation, oaconvolve
from s04_matched_classical import arima_kernel, verify_kernel

DEST = R / "all_baselines"


def filters():
    z = load("z")
    raw = load("raw")
    mask = load("mask")
    sc = np.load(R / "scales.npz")
    grid = [
        (s, a, b)
        for s in (0, 96, 672)
        for a in (0.35, 0.65, 0.85, 0.95, 0.99)
        for b in ((0.35, 0.70, 0.95) if s else (0.0,))
    ]
    kernels = []
    for s, a, b in grid:
        kernel = arima_kernel(a, s, b)
        verify_kernel(a, s, b, kernel)
        kernels.append(kernel)
    W = np.ascontiguousarray(kernels, dtype="float64")
    fftlen = 32768
    fk = rfft(W[:, ::-1], fftlen, axis=-1)
    groups = [np.flatnonzero([g[0] == s for g in grid]) for s in (0, 96, 672)]
    names = ["arima", "daily_sarima", "weekly_sarima", "persistence"]
    targets = [
        create(name + "_prediction", (END - VAL, len(z)), "float32") for name in names
    ]
    chosen = np.empty((len(z), 3), "int16")

    def station(i):
        x = z[i]
        scores = np.zeros(len(W))
        for l in range(START, VAL, fftlen - H):
            h = min(l + fftlen - H, VAL)
            eligible = mask[l:h, i].astype(bool)
            if not eligible.any():
                continue
            fx = rfft(x[l - H : h].astype("float64"), fftlen)
            f = irfft(fk * fx, fftlen)[:, H - 1 : H - 1 + h - l]
            err = (f - x[l:h])[:, eligible]
            scores += np.einsum("ij,ij->i", err, err)
        choices = [g[scores[g].argmin()] for g in groups]
        chosen[i] = choices
        for k, j in enumerate(choices):
            f = oaconvolve(x[VAL - H : END], W[j, ::-1], mode="valid")[:-1]
            np.testing.assert_allclose(f[0], x[VAL - H : VAL] @ W[j], atol=0.0002)
            targets[k][:, i] = np.maximum(0, f * sc["sd"][i] + sc["mu"][i])
        targets[3][:, i] = raw[VAL - 1 : END - 1, i]

    with ThreadPoolExecutor(max_workers=4) as pool:
        for j, _ in enumerate(pool.map(station, range(len(z)))):
            if j % 150 == 0:
                print("ARIMA family station", j, flush=True)
    for arr in targets:
        arr.flush()
    np.savez(DEST / "arima_weights.npz", params=grid, chosen=chosen)
    (C / "arima_family_done").touch()


def panel_arx():
    z = load("z")
    v = load("valid")
    mask = load("mask")
    sc = np.load(R / "scales.npz")
    D = H + 31
    g, rhs = equation(z, v, mask, START, VAL, H)
    g.flat[:: D + 1] += 1
    g[-1, -1] -= 1
    np.testing.assert_allclose(
        cho_solve(cho_factor(g), rhs),
        np.load(R / "ridge.npz")["w"],
        rtol=0.0001,
        atol=0.00002,
    )
    cross = np.empty((len(z), 2, D))
    grams = np.empty((len(z), 2, 2))
    r = np.empty((len(z), 2))
    for i, x in enumerate(z):
        a = mask[START:VAL, i].astype("float64")
        delta = x[START - 1 : VAL - 1] - x[START - 2 : VAL - 2]
        local = np.stack((a, a * delta))
        y = x[START:VAL]
        nfft = next_fast_len(len(y) + 2 * H)
        xf = rfft(x[START - H : VAL].astype("float64"), nfft).conj()
        cross[i, :, :H] = irfft(rfft(local, nfft) * xf, nfft)[:, (-np.arange(H)) % nfft]
        aux = auxiliary(counts(v[i]), H, START, VAL)
        cross[i, :, H:] = local @ aux
        grams[i] = local @ local.T
        r[i] = local @ y
    inv = np.linalg.inv(grams + 100 * np.eye(2)[None])
    system = g - cross.reshape(-1, D).T @ (inv @ cross).reshape(-1, D)
    w = cho_solve(
        cho_factor(system), rhs - cross.reshape(-1, D).T @ (inv @ r[:, :, None]).ravel()
    )
    gamma = (inv @ (r - cross @ w)[:, :, None])[:, :, 0]
    np.savez(DEST / "panel_arx.npz", w=w, gamma=gamma)
    arr = create("panel_arx_prediction", (END - VAL, len(z)), "float32")
    for i, x in enumerate(z):
        f = oaconvolve(x[VAL - H : END], w[H - 1 :: -1], mode="valid")[:-1]
        e = (
            f
            + auxiliary(counts(v[i]), H, VAL, END) @ w[H:]
            + gamma[i, 0]
            + gamma[i, 1] * (x[VAL - 1 : END - 1] - x[VAL - 2 : END - 2])
        )
        arr[:, i] = np.maximum(0, e * sc["sd"][i] + sc["mu"][i])
    arr.flush()
    (C / "panel_arx_done").touch()


if __name__ == "__main__":
    import argparse

    pa = argparse.ArgumentParser()
    pa.add_argument("method", choices=["filters", "arx"])
    filters() if pa.parse_args().method == "filters" else panel_arx()

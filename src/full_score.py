"""Estimate each station's high-flow threshold by hour of the week."""

import numpy as np
import pandas as pd

from full_common import BASE, DT, START, VAL, R, load


def groups(slots):
    t = pd.DatetimeIndex(BASE + slots * DT)
    return (t.day_of_week * 24 + t.hour).to_numpy()


def thresholds():
    import warnings

    raw = load("raw")
    g = groups(np.arange(START, VAL))
    tau = np.empty((168, raw.shape[1]), "float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for hour in range(24):
            data = raw[START:VAL][g % 24 == hour]
            fallback = np.nanquantile(data, 0.9, axis=0)
            for k in range(hour, 168, 24):
                a = data[g[g % 24 == hour] == k]
                tau[k] = np.where(
                    np.isfinite(a).sum(0) >= 24,
                    np.nanquantile(a, 0.9, axis=0),
                    fallback,
                )
    np.save(R / "hotspot_threshold.npy", tau)


if __name__ == "__main__":
    thresholds()

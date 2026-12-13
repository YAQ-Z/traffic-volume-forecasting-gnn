import numpy as np

from full_common import START, VAL, R, load
from s04_weekly_messages import strongest


def main():
    z = load("z")
    edge = load("edge_features")
    known = load("known")
    mask = load("mask")
    n = len(z)
    gram = np.zeros((n, 6, 6))
    rhs = np.zeros((n, 6, 1))

    def batches():
        for lo in range(START, VAL, 1024):
            hi = min(lo + 1024, VAL)
            past = np.ascontiguousarray(
                z[:, lo - 2 : hi - 1].T, dtype="float16"
            ).astype("float32")
            last, delta = past[1:], past[1:] - past[:-1]
            prior, ref, sim = (
                edge[lo - START : hi - START].astype("float32").transpose(2, 0, 1)
            )
            local = np.stack(
                [np.ones_like(last), last, delta, ref, prior, sim], axis=-1
            )
            yield (
                local,
                np.ascontiguousarray(z[:, lo:hi].T),
                mask[lo:hi].astype("float32"),
                known[lo:hi].astype("float32"),
            )

    for local, y, ok, _ in batches():
        X = np.ascontiguousarray((local * ok[:, :, None]).transpose(1, 0, 2))
        gram += X.transpose(0, 2, 1) @ X
        rhs += X.transpose(0, 2, 1) @ (y.T[:, :, None])
    coef = np.linalg.solve(gram + np.eye(6) * 0.1, rhs)[:, :, 0].astype("float32")
    stats = np.zeros((9, n, n))
    for i, (local, y, ok, kn) in enumerate(batches()):
        error = (y - (local * coef).sum(-1)) * ok
        gain = (local[:, :, 1] - local[:, :, 4]) * kn
        delta = local[:, :, 2] * kn
        for dest, left, right in zip(
            stats,
            [ok, error, error**2, ok, error, ok, ok, error, ok],
            [kn, kn, kn, gain, gain, gain**2, delta, delta, delta**2],
        ):
            dest += left.T @ right
        if i % 60 == 0:
            print("Graph correlation block", i, flush=True)
    count, sx, sxx = stats[:3]
    d = np.maximum(count, 1)
    vx = np.maximum(sxx - sx * sx / d, 1e-5)

    def correlation(sy, sxy, syy):
        return np.where(
            count >= 100,
            (sxy - sx * sy / d) / np.sqrt(vx * np.maximum(syy - sy * sy / d, 1e-5)),
            0,
        ).clip(-1, 1)

    score = np.maximum(correlation(*stats[3:6]), correlation(*stats[6:9]))
    full = load("geo")
    strength = (np.sqrt(full) * np.maximum(score, score.T).clip(min=0) ** 2).astype(
        "float32"
    )
    np.fill_diagonal(strength, 0)
    np.savez_compressed(
        R / "graph.npz",
        ids=np.load(R / "scales.npz")["ids"],
        full=full,
        learned12=strongest(strength, 12),
        learned2=strongest(strength, 2),
    )
    print("Graph fit complete", flush=True)


if __name__ == "__main__":
    main()

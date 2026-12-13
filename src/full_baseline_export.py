"""Write and verify all paired forecasts and publish the full-period evaluation."""

import io
import json
import zipfile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import average_precision_score

from full_common import BASE, DT, END, TEST, VAL, C, R, create, load, slot
from full_score import groups
from s04_weekly_messages import strongest

FOLDER = R / "all_baselines"
METHODS = {
    "Traffic_GNN": "gnn",
    "Local_only": "local_only",
    "Ridge": "ridge",
    "Panel_ARX": "panel_arx",
    "HistGB": "histgb",
    "LSTM": "lstm",
    "Weekly_SARIMA": "weekly_sarima",
    "Daily_SARIMA": "daily_sarima",
    "ARIMA": "arima",
    "Persistence": "persistence",
}


def risk_and_index():
    mask = load("mask")
    raw = load("raw")
    tau = np.load(R / "hotspot_threshold.npy")
    geo = csr_matrix(strongest(load("geo"), 12) > 0, dtype="float32")
    risk = create("baselines_risk", (END - VAL, mask.shape[1]), "uint8")
    for lo in range(VAL, END, 96):
        ix = np.arange(lo, lo + 96)
        last = raw[ix - 1]
        prev = tau[groups(ix - 1)]
        risk[ix - VAL] = (
            mask[ix].astype(bool)
            & (last <= prev)
            & np.isfinite(tau[groups(ix)])
            & ((geo @ np.asarray(last > prev, "float32").T).T > 0)
        )
    risk.flush()


def score(names):
    mask = load("mask")
    raw = load("raw")
    risk = load("baselines_risk")
    tau = np.load(R / "hotspot_threshold.npy")
    sd = np.load(R / "scales.npz")["sd"]
    reports = []
    for name in names:
        pred = load(METHODS[name] + "_prediction")
        parts = []
        annual_ranks = []
        annual_truth = []
        day_ae = []

        def report(period, tot, rank, labels):
            n, y_sum, ae, sq, bias, nr, no, tp, fp = tot
            reports.append(
                dict(
                    period=period,
                    method=name,
                    n=int(n),
                    MAE=ae / n,
                    RMSE=np.sqrt(sq / n),
                    WAPE_pct=100 * ae / y_sum,
                    bias=bias / n,
                    onset_AP=average_precision_score(labels, rank),
                    recall_pct=100 * tp / no,
                    FPR_pct=100 * fp / (nr - no),
                    at_risk=int(nr),
                    onsets=int(no),
                )
            )

        for year, a, b in [
            (2023, VAL, TEST),
            (2024, TEST, slot("2025")),
            (2025, slot("2025"), END),
        ]:
            ranks = []
            labels = []
            total = np.zeros(9)
            for lo in range(a, b, 96):
                ix = np.arange(lo, lo + 96)
                ok = mask[ix].astype(bool)
                t = ix - VAL
                y = raw[ix][ok]
                predicted = pred[t][ok]
                assert np.isfinite(predicted).all() and (predicted >= 0).all()
                err = predicted.astype("float64") - y
                ae = np.abs(err).sum()
                rr, nn = np.nonzero(risk[t])
                th = tau[groups(ix)][rr, nn]
                local = pred[t[rr], nn]
                actual = raw[ix[rr], nn] > th
                estimated = local > th
                total += [
                    len(y),
                    y.sum(dtype="float64"),
                    ae,
                    err @ err,
                    err.sum(),
                    len(actual),
                    actual.sum(),
                    (actual & estimated).sum(),
                    (~actual & estimated).sum(),
                ]
                ranks.append((local - th) / sd[nn])
                labels.append(actual)
                if year >= 2024:
                    day_ae.append(ae)
            rank = np.concatenate(ranks)
            truth = np.concatenate(labels)
            report(str(year), total, rank, truth)
            if year >= 2024:
                parts.append(total)
                annual_ranks.append(rank)
                annual_truth.append(truth)
        report(
            "2024-2025",
            np.sum(parts, axis=0),
            np.concatenate(annual_ranks),
            np.concatenate(annual_truth),
        )
        print("Scored", name, reports[-1], flush=True)
        pd.DataFrame(reports[-4:]).to_csv(
            C / f"benchmark_metrics_{name}.csv", index=False
        )
        np.save(C / f"benchmark_daily_{name}.npy", day_ae)
    return reports


def publish_scores():
    df = pd.concat(
        [pd.read_csv(C / f"benchmark_metrics_{name}.csv") for name in METHODS],
        ignore_index=True,
    )
    for period, rows in df.groupby("period"):
        if (
            len(rows) != len(METHODS)
            or rows["n"].nunique() != 1
            or rows["at_risk"].nunique() != 1
        ):
            raise ValueError(f"Unmatched model evaluations for {period}")
    df.to_csv(FOLDER / "metrics.csv", index=False)
    best = (
        df[(df.period == "2023") & ~df.method.isin(["Traffic_GNN", "Local_only"])]
        .sort_values("MAE")
        .iloc[0]
        .method
    )
    g = np.load(C / "benchmark_daily_Traffic_GNN.npy")
    base = np.load(C / f"benchmark_daily_{best}.npy")
    rng = np.random.default_rng(670)
    starts = rng.integers(len(g), size=(2000, (len(g) + 6) // 7))
    ix = ((starts[:, :, None] + np.arange(7)) % len(g)).reshape(2000, -1)[:, : len(g)]
    result = {
        "best_baseline_by_validation_MAE": best,
        "gnn_relative_MAE_reduction_pct": 100 * (1 - g.sum() / base.sum()),
        "paired_week_block_95_pct": np.quantile(
            100 * (1 - g[ix].sum(1) / base[ix].sum(1)), [0.025, 0.975]
        ).tolist(),
    }
    (FOLDER / "comparison.json").write_text(json.dumps(result, indent=2))
    print(
        df[df.period == "2024-2025"].sort_values("MAE").round(4).to_string(index=False),
        flush=True,
    )


def export():
    mask = load("mask")
    raw = load("raw")
    risk = load("baselines_risk")
    tau = np.load(R / "hotspot_threshold.npy")
    ids = np.load(R / "scales.npz")["ids"]
    pred = {name: load(key + "_prediction") for name, key in METHODS.items()}
    tmp = FOLDER / "predictions_all.partial.zip"
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
    ) as archive:
        for lo in range(TEST, END, 96):
            ix = np.arange(lo, lo + 96)
            rr, nn = np.nonzero(mask[ix])
            times = BASE + ix * DT
            stamp = pd.DatetimeIndex(times).strftime("%Y-%m-%d %H:%M").to_numpy()
            endstamp = (
                pd.DatetimeIndex(times + DT).strftime("%Y-%m-%d %H:%M").to_numpy()
            )
            t = ix[rr]
            values = {name: p[t - VAL, nn] for name, p in pred.items()}
            assert all(np.isfinite(v).all() for v in values.values())
            frame = pd.DataFrame(
                dict(
                    issue_local=stamp[rr],
                    interval_end_local=endstamp[rr],
                    station_id=ids[nn],
                    observed_flow=raw[t, nn].astype("int32"),
                    **values,
                    hotspot_threshold=tau[groups(ix)][rr, nn],
                    neighbor_onset_at_risk=risk[t - VAL, nn].astype(bool),
                )
            )
            date = str(times[0].astype("datetime64[D]"))
            with (
                archive.open(f"{date}.csv", "w") as blob,
                io.TextIOWrapper(blob, encoding="utf-8") as writer,
            ):
                frame.to_csv(writer, index=False)
            if lo == TEST:
                frame.to_csv(FOLDER / "example_day.csv", index=False)
            if (lo - TEST) % (96 * 100) == 0:
                print("ZIP day", date, flush=True)
    tmp.replace(FOLDER / "predictions_all.zip")


def verify():
    df = pd.read_csv(FOLDER / "metrics.csv")
    ref = df[df.period == "2024-2025"].set_index("method").loc[list(METHODS)]
    total = 0
    ae = np.zeros(len(METHODS))
    mask = load("mask")
    ids = np.load(R / "scales.npz")["ids"]
    raw = load("raw")
    with zipfile.ZipFile(FOLDER / "predictions_all.zip") as archive:
        assert len(archive.infolist()) == 731
        for day, member in enumerate(archive.infolist()):
            lo = TEST + day * 96
            ix = np.arange(lo, lo + 96)
            rr, nn = np.nonzero(mask[ix])
            t = ix[rr]
            assert (
                member.filename
                == str((BASE + lo * DT).astype("datetime64[D]")) + ".csv"
            )
            with archive.open(member) as f:
                ch = pd.read_csv(f)
            assert len(ch) == len(t) and set(METHODS).issubset(ch.columns)
            if len(ch):
                tim = (
                    pd.DatetimeIndex(BASE + ix * DT)
                    .strftime("%Y-%m-%d %H:%M")
                    .to_numpy()
                )
                assert np.array_equal(ch.issue_local.to_numpy(), tim[rr])
                assert np.array_equal(ch.station_id.to_numpy(), ids[nn])
                obs = ch.observed_flow.to_numpy()
                assert np.array_equal(obs, raw[t, nn])
                ae += np.abs(
                    ch[list(METHODS)].to_numpy(dtype="float64") - obs[:, None]
                ).sum(0)
                total += len(ch)
    np.testing.assert_array_equal(ref["n"].to_numpy(), total)
    np.testing.assert_allclose(ae / total, ref.MAE, rtol=0, atol=0.00001)
    (FOLDER / "archive_check.json").write_text(
        json.dumps(
            dict(
                days=731,
                rows=total,
                methods=list(METHODS),
                max_MAE_difference=float(np.max(abs(ae / total - ref.MAE))),
            ),
            indent=2,
        )
    )
    print("Verified all row keys, truth and model MAEs:", total, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["risk", "score", "publish", "export", "verify"]
    )
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    if args.action == "risk":
        risk_and_index()
    elif args.action == "score":
        score(args.names or list(METHODS))
    elif args.action == "publish":
        publish_scores()
    elif args.action == "export":
        export()
    else:
        verify()

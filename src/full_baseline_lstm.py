"""Original monthly LSTM, sharing identical daily projections within a minibatch."""

import json
import time

import numpy as np
import torch

from full_common import END, START, TEST, VAL, C, H, R, create, load
from full_ridge import counts
from s04_monthly_neural import MonthlyLSTM


def batches(start, end, days=16):
    assert (end - start) % 96 == 0
    return [
        np.arange(t, min(t + days * 96, end), 96, dtype="int64")
        for day in range(start, end, days * 96)
        for t in range(day, day + 96)
    ]


def run(device):
    dest = R / "all_baselines"
    torch.manual_seed(670)
    torch.set_num_threads(3)
    model = MonthlyLSTM().to(device)

    def move(x):
        return torch.from_numpy(np.ascontiguousarray(x)).to(device)

    hist = load("z")
    coverage = np.empty_like(hist)
    for i, v in enumerate(load("valid")):
        coverage[i] = counts(v)
    z = move(np.array(hist, copy=True))
    cov = move(coverage)
    del coverage
    raw = load("raw")
    mask = load("mask")
    sc = np.load(R / "scales.npz")
    mu = move(sc["mu"])
    sd = move(sc["sd"])

    def predict(t, check=False):
        day_starts = np.arange(t[0] - H, t[-1], 96)
        starts = move(day_starts)
        # Each day occurs once in day_starts, even when 30-day windows overlap.
        patches = z.unfold(1, 96, 1)[:, starts, :]
        h = model.day(patches) + model.quality(cov[:, starts + 95, None])
        seq = h.unfold(1, 30, 1).permute(1, 0, 3, 2)
        recent = patches[:, 29:, -8:].permute(1, 0, 2)
        tokens = torch.cat((seq, model.recent(recent.unsqueeze(-1))), dim=2)
        _, (hidden, _) = model.rnn(tokens.reshape(-1, 38, 8).tanh())
        pred = (model.output(hidden[-1]) + model.decode(hidden[-1])).reshape(len(t), -1)
        if check:
            small = np.stack([hist[:4, s - H : s].reshape(4, 30, 96) for s in t[:2]])
            cv = cov[:4, move(t[:2, None] - 1 - 96 * np.arange(29, -1, -1))].permute(
                1, 0, 2
            )
            ref = model((move(small), cv, None), None)
            torch.testing.assert_close(pred[:2, :4], ref, atol=0.00005, rtol=0.00005)
        return pred * sd + mu

    @torch.no_grad()
    def evaluate(start, end, output=None):
        model.eval()
        total = 0.0
        n = 0
        for t in batches(start, end):
            f = predict(t).clamp_min(0).cpu().numpy()
            ok = mask[t].astype(bool)
            total += np.abs(f[ok] - raw[t][ok]).sum(dtype="float64")
            n += ok.sum()
            if output is not None:
                output[t - VAL] = f
        return total / n, int(n)

    with torch.no_grad():
        predict(batches(START, VAL)[0], True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    trace = []
    last = dest / "lstm_state.pt"
    best = dest / "lstm.pt"
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        opt.load_state_dict(state["optimizer"])
        model.load_state_dict(state["model"])
        trace = state["trace"]
    train = batches(START, VAL)
    for epoch in range(len(trace), 4):
        model.train()
        seen = 0
        begin = time.monotonic()
        for pg in opt.param_groups:
            pg["lr"] = [0.002, 0.001, 0.0005, 0.00025][epoch]
        for j, i in enumerate(
            np.random.default_rng(670 + epoch).permutation(len(train))
        ):
            t = train[i]
            f = predict(t)
            ok = move(mask[t].astype("float32"))
            y = move(np.nan_to_num(raw[t]))
            loss = ((f - y).abs() * ok).sum() / (f.numel() * 100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
            opt.step()
            seen += int(mask[t].sum())
            if j % 1000 == 0:
                print(
                    "LSTM",
                    epoch + 1,
                    j,
                    "of",
                    len(train),
                    "seconds",
                    round(time.monotonic() - begin, 1),
                    flush=True,
                )
        assert seen == 266788586
        mae, rows = evaluate(VAL, TEST)
        assert rows == 40915406 and np.isfinite(mae)
        if not trace or mae < min(v["MAE"] for v in trace):
            torch.save(model.state_dict(), best)
        trace.append(dict(epoch=epoch + 1, train_rows=seen, MAE=float(mae)))
        print(trace[-1], flush=True)
        tmp = last.with_suffix(".tmp")
        torch.save(
            dict(model=model.state_dict(), optimizer=opt.state_dict(), trace=trace), tmp
        )
        tmp.replace(last)
        (dest / "lstm_epochs.json").write_text(json.dumps(trace, indent=2))
    model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    p = create("lstm_prediction", (END - VAL, len(mu)), "float32")
    print(evaluate(VAL, END, p), flush=True)
    p.flush()
    (C / "lstm_done").touch()


if __name__ == "__main__":
    import argparse

    pa = argparse.ArgumentParser()
    pa.add_argument("--device", default="cpu")
    run(pa.parse_args().device)

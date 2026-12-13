"""Train the existing two-layer Forecast using complete, shuffled training snapshots."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from full_common import END, START, TEST, VAL, C, R, create, load
from full_features import blocks, native_encoder, read_block
from s04_weekly_gnn import Forecast


def streamed_reader():
    z = load("z")
    valid = load("valid")
    encode = native_encoder()

    def read(ab, n):
        lo, hi = ab
        data = np.empty((n, hi - lo, 302), dtype="float16")
        encode(
            z.ctypes.data,
            valid.ctypes.data,
            n,
            z.shape[1],
            lo,
            hi - lo,
            data.ctypes.data,
            4,
        )
        return data

    return read


def main(device, epochs=4, local_only=False):
    torch.manual_seed(670)
    torch.set_num_threads(4)
    n = load("raw").shape[1]
    m = Forecast(273).to(device)

    def tensor(a):
        return torch.from_numpy(np.array(a, copy=True)).to(device)

    graph = None
    folder = R
    reader = read_block
    prediction_name = "gnn"
    if local_only:
        folder = R / "neighbor_ablation"
        folder.mkdir(exist_ok=True)
        reader = streamed_reader()
        prediction_name = "local_only"
    else:
        graphs = np.load(R / "graph.npz")
        graph = tuple(tensor(graphs[k]) for k in ("full", "learned12", "learned2"))
        if device == "cpu":
            graph = (graph[0], graph[1].to_sparse_csr(), graph[2].to_sparse_csr())
    meta = np.load(R / "scales.npz")
    mu = tensor(meta["mu"])
    sd = tensor(meta["sd"])
    mask = load("mask")
    known = load("known")
    raw = load("raw")
    opt = torch.optim.AdamW(m.parameters(), lr=0.0014, weight_decay=0.0001)
    train_blocks = blocks(START, VAL)
    val_blocks = blocks(VAL, TEST)

    def iterate(order):
        with ThreadPoolExecutor(max_workers=2) as pool:
            it = iter(order)
            pending = [(ab, pool.submit(reader, ab, n)) for _, ab in zip(range(2), it)]
            while pending:
                ab, f = pending.pop(0)
                entry = next(it, None)
                if entry is not None:
                    pending.append((entry, pool.submit(reader, entry, n)))
                yield ab, f.result()

    def batch(ab, data, idx):
        t = ab[0] + idx
        x = (
            torch.from_numpy(np.ascontiguousarray(data[:, idx, :].transpose(1, 0, 2)))
            .to(device)
            .float()
        )
        kn = tensor(known[t].astype("float32"))
        y = tensor(np.nan_to_num(raw[t]))
        ok = tensor(mask[t].astype("float32"))
        pred = m(x[:, :, :273], x[:, :, 273:], kn, graph) * sd + mu
        return pred, y, ok

    @torch.no_grad()
    def evaluate(segments, output=None):
        m.eval()
        total = 0.0
        rows = 0
        for ab, data in iterate(segments):
            for lo in range(0, ab[1] - ab[0], 32):
                ix = np.arange(lo, min(lo + 32, ab[1] - ab[0]))
                pred, y, ok = batch(ab, data, ix)
                pred = pred.clamp_min(0)
                total += ((pred - y).abs() * ok).sum().item()
                rows += int(ok.sum().item())
                if output is not None:
                    output[ab[0] - VAL + ix] = pred.cpu().numpy()
        return total / rows, rows

    last = folder / "training_state.pt"
    best = folder / ("local_only.pt" if local_only else "traffic_gnn.pt")
    history = []
    first = 0
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=True)
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history = ck["history"]
        first = len(history)
    for epoch in range(first, epochs):
        rng = np.random.default_rng(670 + epoch)
        order = [train_blocks[j] for j in rng.permutation(len(train_blocks))]
        m.train()
        begin = time.monotonic()
        row_count = 0
        lr = [0.0014, 0.0007, 0.00035, 0.00018][epoch]
        for pg in opt.param_groups:
            pg["lr"] = lr
        for j, (ab, data) in enumerate(iterate(order)):
            ix = rng.permutation(ab[1] - ab[0])
            row_count += int(mask[ab[0] : ab[1]].sum())
            for lo in range(0, len(ix), 32):
                pred, y, ok = batch(ab, data, ix[lo : lo + 32])
                loss = ((pred - y).abs() * ok).sum() / (pred.numel() * 100)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 3.0)
                opt.step()
            if j % 160 == 0:
                print(
                    "epoch",
                    epoch + 1,
                    "block",
                    j,
                    "of",
                    len(order),
                    "seconds",
                    round(time.monotonic() - begin, 1),
                    flush=True,
                )
        assert row_count == int(mask[START:VAL].sum())
        mae, vr = evaluate(val_blocks)
        assert np.isfinite(mae)
        if not history or mae < min(r["val_mae"] for r in history):
            torch.save(m.state_dict(), best)
        history.append(
            dict(epoch=epoch + 1, train_rows=row_count, val_rows=vr, val_mae=mae)
        )
        tmp = last.with_suffix(".tmp")
        torch.save(
            dict(model=m.state_dict(), optimizer=opt.state_dict(), history=history), tmp
        )
        tmp.replace(last)
        (folder / "epochs.json").write_text(json.dumps(history, indent=2))
        print("Completed", history[-1], flush=True)
        if len(history) >= 3 and min(r["val_mae"] for r in history[-2:]) > min(
            r["val_mae"] for r in history[:-2]
        ):
            break
    m.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    out = create(prediction_name + "_prediction", (END - VAL, n), "float32")
    print(
        "Final val and test", evaluate(val_blocks + blocks(TEST, END), out), flush=True
    )
    out.flush()
    (C / (prediction_name + "_done")).touch()


if __name__ == "__main__":
    import argparse

    pa = argparse.ArgumentParser()
    pa.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    pa.add_argument("--local-only", action="store_true")
    args = pa.parse_args()
    main(args.device, local_only=args.local_only)

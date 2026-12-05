"""AI-generated exploratory S04 direction audit and controlled graph experiment.

This is an experimental scaffold, not a reproduction of a published GNN.
Run from the study/SI670/project copy; old experiments are left intact.
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

from s04_data import ROOT, distances
from s04_core import (ExperimentData, DEFINITIONS, pair_correlation, topk_graph,
                      row_normalize, choose_cutoff, scores, event_alarm_scores)
from s04_models import masked_loss

KINDS = ['self', 'regional', 'geo', 'fusion', 'road_geo', 'road_fusion',
         'matched_random', 'attention_geo', 'attention_road', 'static_attention_road']
METADATA = ROOT / 'reports/s04_direction_audit/d04_text_meta_2022_12_13.txt'


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def road_support(metadata, distance, radius=3.):
    route, direction = metadata.Fwy.to_numpy(), metadata.Dir.to_numpy()
    return ((route[:, None] == route[None, :]) &
            (direction[:, None] == direction[None, :]) &
            (distance <= radius) & ~np.eye(len(metadata), dtype=bool))


def masked_attention(logits, support, k=8):
    """No invented edges or NaNs when a node has fewer than k/no candidates."""
    masked = logits.masked_fill(~support, -1e9)
    vals, inds = masked.topk(min(k, logits.shape[-1]), dim=-1)
    weights = vals.softmax(-1) * (vals > -1e8)
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
    return torch.zeros_like(logits).scatter(-1, inds, weights)


def prepare_direction(out):
    source = ROOT / 'data/processed/s04_ab/series.npz'
    old = np.load(source)
    meta = pd.read_csv(METADATA, sep='\t').set_index('ID').loc[old['ids']].reset_index()
    if meta.ID.duplicated().any() or meta[['Latitude', 'Longitude', 'Fwy', 'Dir']].isna().any().any():
        raise ValueError('Metadata must match each station exactly once')
    coordinates = meta[['Latitude', 'Longitude']].to_numpy()
    meta['old_latitude'], meta['old_longitude'] = old['coords'].T
    meta['coordinate_shift_km'] = np.diag(distances(old['coords'], coordinates))
    meta['anchor_km'] = distances(coordinates, [[37.36, -121.90]])[:, 0]
    keep = meta.anchor_km.to_numpy() <= 5.
    meta['retained'] = keep
    meta.to_csv(out / 'metadata_audit.csv', index=False)
    # All inclusion rules use the pre-2023 metadata, never future labels/scores.
    path = out / 'series.npz'
    np.savez_compressed(path, values=old['values'][:, keep], valid=old['valid'][:, keep],
                        relaxed_valid=old['relaxed_valid'][:, keep], times=old['times'],
                        ids=old['ids'][keep], coords=coordinates[keep])
    return path, meta.loc[keep].reset_index(drop=True), meta


class DirectionData(ExperimentData):
    def __init__(self, path, metadata):
        super().__init__(path)
        self.metadata = metadata
        assert np.array_equal(metadata.ID.to_numpy(), self.ids)
        self.road_candidates = road_support(metadata, self.distance)
        self.road_expansion_neighbors = road_support(metadata, self.distance, radius=2.)
        prior = np.exp(-self.distance / 2).astype('float32')
        np.fill_diagonal(prior, 0)
        r, v = self.residual[self.train_rows], self.valid[self.train_rows]
        corr = np.maximum(pair_correlation(r, r, v, v), 0)
        self.fusion_prior = (prior * (.25 + .75 * corr)).astype('float32')
        road_geo = topk_graph(prior * self.road_candidates)
        # Random control preserves incoming degree and each row's weight multiset.
        rng = np.random.default_rng(991)
        random = np.zeros_like(prior)
        for i in range(self.n):
            weights = road_geo[i, road_geo[i] > 0]
            choices = rng.choice(np.flatnonzero(np.arange(self.n) != i), len(weights), replace=False)
            random[i, choices] = weights
        self.graphs.update(regional=row_normalize(np.ones_like(prior) - np.eye(self.n, dtype='float32')),
                           fusion=topk_graph(self.fusion_prior), road_geo=road_geo,
                           road_fusion=topk_graph(self.fusion_prior * self.road_candidates),
                           matched_random=random)
        self.graphs['attention_geo'] = self.graphs['fusion']
        self.graphs['attention_road'] = self.graphs['road_fusion']
        self.graphs['static_attention_road'] = self.graphs['road_fusion']

    def corridor_masks(self, idx):
        _, mask, _ = self.labels(idx)
        return np.stack([mask[..., 2*k+1] &
                         ((self.states[k][idx].astype('float32') @ self.road_expansion_neighbors.T) > 0)
                         for k in range(3)], -1)


class DirectionGraphNet(nn.Module):
    def __init__(self, features, data, kind, width=32):
        super().__init__()
        self.kind = kind
        self.encoder = nn.Sequential(nn.Linear(features, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.self_layer = nn.Linear(width, width)
        self.message_layer = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 6)
        self.register_buffer('adj', torch.tensor(data.graphs[kind]))
        self.register_buffer('prior', torch.tensor(data.fusion_prior))
        support = data.candidates if kind == 'attention_geo' else data.road_candidates
        self.register_buffer('support', torch.tensor(support))
        if kind.startswith('attention_'):
            self.query = nn.Linear(width, 16, bias=False)
            self.key = nn.Linear(width, 16, bias=False)
        elif kind == 'static_attention_road':
            self.query_embedding = nn.Parameter(torch.randn(data.n, 16)*.1)
            self.key_embedding = nn.Parameter(torch.randn(data.n, 16)*.1)

    def adjacency(self, h):
        if self.kind.startswith('attention_'):
            q, k = self.query(h), self.key(h)
        elif self.kind == 'static_attention_road':
            q, k = self.query_embedding, self.key_embedding
        else:
            return self.adj
        logits = q @ k.transpose(-1, -2) / 4 + self.prior.clamp_min(1e-8).log()
        return masked_attention(logits, self.support)

    def forward(self, x):
        h = self.encoder(x)
        message = self.adjacency(h) @ h
        return self.head(torch.relu(self.self_layer(h) + self.message_layer(message)))


def predict(model, x, batch=96):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(x[i:i+batch])).sigmoid().numpy()
                               for i in range(0, len(x), batch)])


def fit(data, kind, seed, train_idx, tx, vx, epochs):
    torch.manual_seed(seed)
    model = DirectionGraphNet(tx.shape[-1], data, kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    y, mask, _ = data.labels(train_idx)
    vy, vm, _ = data.labels(data.splits['validation'])
    rng = np.random.default_rng(seed)
    best, state, best_epoch = float('inf'), None, None
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch in np.array_split(rng.permutation(len(train_idx)), int(np.ceil(len(train_idx)/64))):
            logits = model(torch.from_numpy(tx[batch]))
            loss = masked_loss(logits, torch.from_numpy(y[batch].astype('float32')),
                               torch.from_numpy(mask[batch].astype('float32')))
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        p = np.clip(predict(model, vx), 1e-6, 1-1e-6)
        loss = -(vy*np.log(p)+(1-vy)*np.log(1-p))
        score = float(((loss*vm).sum((0, 1))/np.maximum(vm.sum((0, 1)), 1)).mean())
        history.append(dict(epoch=epoch+1, train_bce=float(np.mean(losses)), validation_bce=score))
        if score < best:
            best, state, best_epoch = score, copy.deepcopy(model.state_dict()), epoch+1
        if epoch == 0 or (epoch+1) % 25 == 0:
            print(f'{kind} seed={seed} epoch={epoch+1} validation_bce={score:.5f}', flush=True)
    model.load_state_dict(state)
    return model, history, best_epoch


def tasks(data, idx):
    y, masks, local = data.labels(idx)
    corridor = data.corridor_masks(idx)
    for k, definition in enumerate(DEFINITIONS):
        for task, head, mask in [('state', 2*k, masks[..., 2*k]),
                                  ('onset', 2*k+1, masks[..., 2*k+1]),
                                  ('local_expansion', 2*k+1, local[..., k]),
                                  ('corridor_expansion', 2*k+1, corridor[..., k])]:
            yield definition, task, head, y[..., head], mask


def evaluate(data, dest, kind, seed, predictions, extra):
    rows, days, cuts = [], [], {}
    for definition, task, head, y, mask in tasks(data, data.splits['validation']):
        cuts[definition + ':' + task] = choose_cutoff(y, predictions['validation'][..., head], mask)
    for split, p in predictions.items():
        idx = data.splits[split]
        np.savez_compressed(dest / f'{split}_predictions.npz', probabilities=p.astype('float32'), origins=idx)
        for definition, task, head, y, mask in tasks(data, idx):
            cutoff = cuts[definition + ':' + task]
            row = dict(model=kind, seed=seed, split=split, definition=definition, task=task,
                       **scores(y, p[..., head], mask, cutoff))
            if task == 'onset':
                row.update(event_alarm_scores(data, idx, head//2, p[..., head], mask, cutoff))
            rows.append(row)
            if definition == 'calendar_hysteresis':
                dates = data.times[idx].normalize()
                for date in dates.unique():
                    which = np.asarray(dates == date)
                    yy, pp = y[which][mask[which]], p[which, :, head][mask[which]]
                    if len(yy) and yy.any() and not yy.all():
                        days.append(dict(model=kind, seed=seed, split=split, task=task,
                                         date=str(date.date()), ap=float(average_precision_score(yy, pp)),
                                         positives=int(yy.sum()), n=len(yy)))
    pd.DataFrame(rows).to_csv(dest / 'metrics.csv', index=False)
    pd.DataFrame(days).to_csv(dest / 'daily_metrics.csv', index=False)
    write_json(dest / 'completed.json', dict(model=kind, seed=seed, cutoffs=cuts, **extra))


def graph_audit(data, out):
    rows = []
    for kind in KINDS:
        if 'attention' in kind:
            continue
        a = data.graphs[kind]; edges = a > 0
        same_route = data.metadata.Fwy.to_numpy()[:, None] == data.metadata.Fwy.to_numpy()[None, :]
        same_dir = data.metadata.Dir.to_numpy()[:, None] == data.metadata.Dir.to_numpy()[None, :]
        rows.append(dict(graph=kind, edges=int(edges.sum()),
                         mean_in_degree=float(edges.sum(1).mean()),
                         mean_edge_km=float(data.distance[edges].mean()),
                         same_route_direction_fraction=float((same_route & same_dir)[edges].mean()),
                         same_route_other_direction_fraction=float((same_route & ~same_dir)[edges].mean())))
    pd.DataFrame(rows).to_csv(out / 'graph_audit.csv', index=False)
    np.savez_compressed(out / 'graphs.npz', **{k:data.graphs[k] for k in KINDS},
                        road_candidates=data.road_candidates, road_expansion_neighbors=data.road_expansion_neighbors,
                        distance=data.distance, ids=data.ids, coords=data.coords)
    rows = []
    for split, idx in data.splits.items():
        for definition, task, _, y, mask in tasks(data, idx):
            rows.append(dict(split=split, definition=definition, task=task, n=int(mask.sum()),
                             positives=int(y[mask].sum()), prevalence=float(y[mask].mean())))
    pd.DataFrame(rows).to_csv(out / 'label_audit.csv', index=False)


def run_classical(data, out, seed, train_idx, tx, vx, ex):
    y, mask, _ = data.labels(train_idx)
    for kind in ['logistic', 'histgb', 'histgb_road']:
        dest = out / f'{kind}_seed{seed}'
        if (dest / 'completed.json').exists():
            continue
        dest.mkdir(exist_ok=True); started = time.time()
        def features(x):
            if kind != 'histgb_road':
                return x
            cols = [0, 1, 3, 6, 12, 24, 48, 49, 54, 55, 57, 58, 60, 61]
            neighbor = np.einsum('ij,bjf->bif', data.graphs['road_fusion'], x[..., cols])
            return np.concatenate([x, neighbor], -1)
        train, validation, development = features(tx), features(vx), features(ex)
        dim = train.shape[-1]; train = train.reshape(-1, dim)
        vp, ep, models = [], [], []
        for head in range(6):
            eligible = np.flatnonzero(mask[..., head].ravel())
            chosen = np.random.default_rng(seed+head).choice(eligible, min(60000, len(eligible)), replace=False)
            if kind == 'logistic':
                model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, C=.1))
            else:
                model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=30,
                            learning_rate=.08, l2_regularization=1, early_stopping=False, random_state=seed)
            model.fit(train[chosen], y[..., head].ravel()[chosen])
            vp.append(model.predict_proba(validation.reshape(-1, dim))[:, 1].reshape(validation.shape[:2]))
            ep.append(model.predict_proba(development.reshape(-1, dim))[:, 1].reshape(development.shape[:2]))
            models.append(model)
        import joblib
        joblib.dump(models, dest / 'models.joblib', compress=3)
        evaluate(data, dest, kind, seed, {'validation':np.stack(vp, -1), 'development':np.stack(ep, -1)},
                 dict(seconds=time.time()-started, kind='classical'))
        print(f'Completed {kind}: {time.time()-started:.1f}s', flush=True)


def summarize(out):
    frames = [pd.read_csv(p) for p in out.glob('*/metrics.csv')]
    all_metrics = pd.concat(frames, ignore_index=True)
    all_metrics.to_csv(out / 'all_metrics.csv', index=False)
    daily = pd.concat([pd.read_csv(p) for p in out.glob('*/daily_metrics.csv')], ignore_index=True)
    daily.to_csv(out / 'all_daily_metrics.csv', index=False)
    # Paired bootstrap of day-macro AP differences; seeds are averaged within day.
    # This is not a CI for pooled AP and does not account for all inter-day dependence.
    comparisons = []
    for split in ['validation', 'development']:
        for task in ['state', 'onset', 'local_expansion', 'corridor_expansion']:
            d = daily[(daily.split == split) & (daily.task == task)]
            for model in KINDS[1:]:
                joined = d[d.model == model].merge(d[d.model == 'self'], on=['seed', 'date'], suffixes=('_a', '_b'))
                diffs = (joined.assign(diff=joined.ap_a-joined.ap_b).groupby('date')['diff'].mean()).to_numpy()
                if not len(diffs):
                    continue
                boot = np.random.default_rng(20261106).choice(diffs, (2000, len(diffs)), replace=True).mean(1)
                comparisons.append(dict(split=split, task=task, model=model, days=len(diffs),
                    mean_daily_ap_difference=float(diffs.mean()), low=float(np.quantile(boot, .025)),
                    high=float(np.quantile(boot, .975))))
    pd.DataFrame(comparisons).to_csv(out / 'paired_daily_comparisons.csv', index=False)
    main = all_metrics[all_metrics.definition.eq('calendar_hysteresis')]
    summary = main.groupby(['split', 'model', 'task']).agg(ap_mean=('ap', 'mean'), ap_min=('ap', 'min'),
                    ap_max=('ap', 'max'), f1_mean=('f1', 'mean'), precision_mean=('precision', 'mean'),
                    recall_mean=('recall', 'mean'), prevalence=('prevalence', 'first')).reset_index()
    summary.to_csv(out / 'primary_summary.csv', index=False)
    print(summary[summary.split.eq('development')].pivot(index='model', columns='task', values='ap_mean').round(4).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', default='s04_direction_v1')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43])
    parser.add_argument('--kinds', nargs='+', default=KINDS, choices=KINDS)
    parser.add_argument('--skip-classical', action='store_true')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = ROOT / 'results' / args.tag; out.mkdir(parents=True, exist_ok=True)
    codepaths = [Path(__file__), *(ROOT / 'src' / n for n in ['s04_core.py', 's04_data.py', 's04_models.py'])]
    config = dict(epochs=args.epochs, seeds=args.seeds, kinds=args.kinds, skip_classical=args.skip_classical,
                  anchor=[37.36, -121.90], radius_km=5, candidate_radius_km=3,
                  expansion_radius_km=2, metadata_date='2022-12-13',
                  metadata_sha256=hashlib.sha256(METADATA.read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256((ROOT/'data/processed/s04_ab/series.npz').read_bytes()).hexdigest(),
                  code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in codepaths})
    if (out / 'config.json').exists() and json.loads((out/'config.json').read_text()) != config:
        raise ValueError('Configuration changed; choose a new tag')
    write_json(out / 'config.json', config)
    snapshot = out/'source'; snapshot.mkdir(exist_ok=True)
    for path in codepaths:
        (snapshot/path.name).write_bytes(path.read_bytes())
    path, meta, audit = prepare_direction(out)
    data = DirectionData(path, meta)
    graph_audit(data, out)
    print(f'Nodes {len(audit)} -> {data.n}; metadata exclusions: {audit.loc[~audit.retained,"ID"].tolist()}', flush=True)
    if args.audit_only:
        return
    vi, ei = data.splits['validation'], data.splits['development']
    vx, ex = data.features(vi), data.features(ei)
    for split in ['validation', 'development']:
        idx=data.splits[split]; y,m,e=data.labels(idx)
        np.savez_compressed(out/f'{split}_targets.npz', y=y, mask=m, local_expansion=e,
                            corridor_expansion=data.corridor_masks(idx), origins=idx, times=data.times[idx].to_numpy())
    for seed in args.seeds:
        train_idx = np.sort(np.random.default_rng(seed).choice(data.splits['train'], min(2400, len(data.splits['train'])), replace=False))
        np.save(out/f'train_origins_seed{seed}.npy', train_idx)
        tx=data.features(train_idx)
        for kind in args.kinds:
            dest=out/f'{kind}_seed{seed}'
            if (dest/'completed.json').exists():
                continue
            dest.mkdir(exist_ok=True); started=time.time()
            model, history, best_epoch=fit(data, kind, seed, train_idx, tx, vx, args.epochs)
            pd.DataFrame(history).to_csv(dest/'learning_curve.csv', index=False)
            torch.save(model.state_dict(), dest/'model.pt')
            predictions={'validation':predict(model, vx), 'development':predict(model, ex)}
            with torch.no_grad():
                sample=torch.from_numpy(vx[::max(1,len(vx)//32)])
                adj=model.adjacency(model.encoder(sample)).numpy()
            np.savez_compressed(dest/'adjacency_samples.npz', adjacency=adj)
            evaluate(data, dest, kind, seed, predictions, dict(seconds=time.time()-started, best_epoch=best_epoch,
                parameters=sum(p.numel() for p in model.parameters()), kind='neural',
                edge_weight_std=float(adj.std(0).mean()) if adj.ndim==3 else 0,
                mean_degree=float((adj>0).sum(-1).mean())))
            print(f'Completed {kind} seed={seed}: {time.time()-started:.1f}s', flush=True)
        if seed == args.seeds[0] and not args.skip_classical:
            run_classical(data, out, seed, train_idx, tx, vx, ex)
    summarize(out)


if __name__ == '__main__':
    main()

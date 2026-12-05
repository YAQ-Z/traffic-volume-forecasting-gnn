"""AI-generated, causal event definitions and incoming graph construction."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, precision_recall_curve
from s04_data import distances, TRAIN_END, VAL_END, END

DEFINITIONS = ['node_q90', 'calendar_q90', 'calendar_hysteresis']
HORIZON = 6
CONFIRM = 3
LOOKAHEAD = HORIZON + CONFIRM - 1
HISTORY = 24
LAGS = [0, 1, 3, 6]


def event_states(high, low, valid, entry=3, exit_steps=1):
    """Onsets backdated for supervision only; state/known at t are causal.

    After a gap, require a below-low observation to re-establish inactive state.
    This avoids labelling recovery from a missing episode as a fresh onset.
    """
    shape = high.shape
    state = np.zeros(shape, bool)
    known_out = np.zeros(shape, bool)
    onsets = np.zeros(shape, bool)
    runs = np.zeros(shape, np.int16)
    active = np.zeros(shape[1], bool)
    known = np.zeros(shape[1], bool)
    up = np.zeros(shape[1], np.int16)
    down = np.zeros(shape[1], np.int16)
    for t in range(shape[0]):
        good = valid[t]
        known &= good
        active &= good
        known |= good & low[t]
        up = np.where(good & high[t] & known, up+1, 0).clip(0, 32000)
        down = np.where(good & low[t], down+1, 0).clip(0, 32000)
        entering = ~active & known & (up >= entry)
        if t >= entry-1:
            onsets[t-entry+1, entering] = True
        active |= entering
        active &= ~(down >= exit_steps)
        state[t] = active
        known_out[t] = known
        runs[t] = up
    return state, known_out, onsets, runs


def row_normalize(a):
    return np.divide(a, a.sum(-1, keepdims=True), out=np.zeros_like(a), where=a.sum(-1, keepdims=True)>0)


def topk_graph(score, k=8):
    score = np.maximum(score, 0).copy()
    np.fill_diagonal(score, 0)
    indices = np.argsort(score, axis=1)[:, -k:]
    a = np.zeros_like(score)
    np.put_along_axis(a, indices, np.take_along_axis(score, indices, axis=1), axis=1)
    return row_normalize(a).astype('float32')


def pair_correlation(source, target, source_valid, target_valid, min_count=100):
    """Output [target, source], on pairwise-valid data, never fill gaps as evidence."""
    x = np.where(source_valid, source, 0).astype('float64')
    y = np.where(target_valid, target, 0).astype('float64')
    mx, my = source_valid.astype('float64'), target_valid.astype('float64')
    count = my.T @ mx
    safe = np.maximum(count, 1)
    sx, sy = my.T @ x, y.T @ mx
    cov = y.T @ x - sx*sy/safe
    vx = my.T @ (x*x) - sx*sx/safe
    vy = (y*y).T @ mx - sy*sy/safe
    corr = np.divide(cov, np.sqrt(np.maximum(vx*vy, 1e-10)))
    corr[(count < min_count) | (vx < 1e-8) | (vy < 1e-8)] = 0
    return np.clip(corr, -1, 1).astype('float32')


class ExperimentData:
    def __init__(self, path):
        d = np.load(path)
        self.values = d['values']
        self.valid = d['valid']
        self.relaxed_valid = d['relaxed_valid']
        self.times = pd.DatetimeIndex(d['times'])
        self.ids, self.coords = d['ids'], d['coords']
        self.n = len(self.ids)
        self.train_rows = np.flatnonzero(self.times < TRAIN_END)
        self.groups = ((self.times.dayofweek >= 5)*24 + self.times.hour).to_numpy()
        log = np.log1p(np.maximum(self.values, 0))
        masked = np.where(self.valid, log, np.nan)
        self.mean = np.nanmean(masked[self.train_rows], axis=0)
        self.scale = np.maximum(np.nanstd(masked[self.train_rows],axis=0), .1)
        self.profile = np.zeros((48,self.n), 'float32')
        q90 = np.zeros_like(self.profile)
        q75 = np.zeros_like(self.profile)
        for g in range(48):
            rows = self.train_rows[self.groups[self.train_rows] == g]
            self.profile[g] = np.nanmedian(masked[rows], axis=0)
            q90[g] = np.nanquantile(masked[rows], .90, axis=0)
            q75[g] = np.nanquantile(masked[rows], .75, axis=0)
        node90 = np.nanquantile(masked[self.train_rows], .90, axis=0)
        self.thresholds = [np.tile(node90,(48,1)), q90, q90]
        self.low_thresholds = [np.tile(node90,(48,1)), q90, q75]
        self.log = log
        self.z = np.nan_to_num((masked-self.mean)/self.scale, nan=0).astype('float32')
        self.residual = np.nan_to_num((masked-self.profile[self.groups])/self.scale,nan=0).astype('float32')
        self.high, self.states, self.known, self.onsets, self.runs = [], [], [], [], []
        for i in range(3):
            high = log > self.thresholds[i][self.groups]
            low = log <= self.low_thresholds[i][self.groups]
            state, known, onset, runs = event_states(high,low,self.valid,exit_steps=2 if i==2 else 1)
            self.high.append(high)
            self.states.append(state)
            self.known.append(known)
            self.onsets.append(onset)
            self.runs.append(runs)
        self.distance = distances(self.coords)
        self.expansion_neighbors = (self.distance <= 2) & ~np.eye(self.n,dtype=bool)
        # Lagged graph messages also use weekly features; reserve their full history.
        self.origins = np.arange(2016+max(LAGS), len(self.times)-LOOKAHEAD, 3)
        self.splits = {}
        for name,a,b in [('train','2023-01-01',TRAIN_END),('validation',TRAIN_END,VAL_END),('development',VAL_END,END)]:
            idx = self.origins[(self.times[self.origins]>=a) & (self.times[self.origins+LOOKAHEAD]<b)]
            self.splits[name] = idx
        self.graphs, self.edge_lags, self.candidates = self.make_graphs()

    def make_graphs(self):
        prior = np.exp(-self.distance/2).astype('float32')
        np.fill_diagonal(prior, 0)
        geo = topk_graph(prior)
        candidates = np.zeros_like(prior, dtype=bool)
        close = np.argsort(self.distance + np.eye(self.n)*1e6, axis=1)[:,:24]
        np.put_along_axis(candidates, close, True, axis=1)
        r, v = self.residual[self.train_rows], self.valid[self.train_rows]
        corr = np.maximum(pair_correlation(r,r,v,v),0)
        # Correlation can discover geographically distant functional relationships.
        graphs = {'self':np.eye(self.n,dtype='float32'), 'geo':geo,
                  'corr':topk_graph(corr), 'fusion':topk_graph(np.sqrt(prior*np.maximum(corr,0))),
                  'random':topk_graph(np.random.default_rng(991).random((self.n,self.n)).astype('float32'))}
        lagcorr = np.stack([np.maximum(pair_correlation(r[:-lag],r[lag:],v[:-lag],v[lag:]),0) for lag in LAGS[1:]])
        best = lagcorr.argmax(axis=0)
        edge_lags = np.asarray(LAGS[1:])[best]
        graphs['lag'] = topk_graph(np.sqrt(prior*lagcorr.max(axis=0)))
        graphs['rolling'] = graphs['fusion']
        graphs['attention'] = graphs['fusion']
        graphs['adaptive_static'] = graphs['fusion']
        return graphs, edge_lags, candidates

    def features(self, origins):
        idx = np.asarray(origins)
        if idx.min() < 2016 or idx.max() >= len(self.times):
            raise ValueError('Feature origins do not have complete past context')
        history = idx[:,None]-np.arange(HISTORY)
        # [batch,node,history], newest first; dynamic correlation reads these exact slots.
        r = self.residual[history].transpose(0,2,1)
        m = self.valid[history].transpose(0,2,1).astype('float32')
        parts = [r,m,self.z[idx,...,None],(self.z[idx]-self.z[idx-1])[...,None]]
        for lag in [288,2016]:
            parts.extend([self.z[idx-lag,...,None],self.valid[idx-lag,...,None]])
        for i in range(3):
            margin = (self.log[idx]-self.thresholds[i][self.groups[idx]])/self.scale
            parts.extend([np.where(self.valid[idx],margin,0)[...,None],self.states[i][idx,...,None],
                          (np.minimum(self.runs[i][idx],12)/12)[...,None]])
        t = self.times[idx]
        for phase in [(t.hour.to_numpy()*60+t.minute.to_numpy())/1440,t.dayofweek.to_numpy()/7]:
            for a in [np.sin(2*np.pi*phase),np.cos(2*np.pi*phase)]:
                parts.append(np.broadcast_to(a[:,None,None],(len(idx),self.n,1)))
        for a in [self.mean,self.scale,(self.coords[:,0]-37.36)*10,(self.coords[:,1]+121.90)*10]:
            parts.append(np.broadcast_to(a[None,:,None],(len(idx),self.n,1)))
        return np.nan_to_num(np.concatenate(parts,axis=-1),nan=0,posinf=0,neginf=0).astype('float32')

    def labels(self, origins):
        idx = np.asarray(origins)
        valid_window = np.stack([self.valid[idx+j] for j in range(LOOKAHEAD+1)]).all(axis=0)
        ys, masks, expansions = [], [], []
        for i in range(3):
            known = self.known[i][idx]
            state = self.states[i][idx+HORIZON]
            onset = np.stack([self.onsets[i][idx+j] for j in range(1,HORIZON+1)]).any(axis=0)
            risk = known & ~self.states[i][idx] & ~self.high[i][idx] & valid_window
            smask = known & self.known[i][idx+HORIZON] & valid_window
            neighbor_hot = (self.states[i][idx].astype('float32') @ self.expansion_neighbors.T) > 0
            ys.extend([state,onset]); masks.extend([smask,risk]); expansions.append(risk & neighbor_hot)
        return np.stack(ys,-1), np.stack(masks,-1), np.stack(expansions,-1)


def choose_cutoff(y,p,mask):
    y,p = y[mask],p[mask]
    if not len(y) or not y.any(): return .5
    precision, recall, cuts = precision_recall_curve(y,p)
    f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    return float(cuts[np.argmax(f1)])


def scores(y,p,mask,cutoff):
    yy,pp = y[mask],p[mask]
    if not len(yy): return dict(n=0)
    pred = pp >= cutoff
    prevalence = float(yy.mean())
    ap = float(average_precision_score(yy,pp)) if yy.any() and not yy.all() else None
    union = ((y | (p >= cutoff)) & mask).sum(1)
    inter = ((y & (p >= cutoff)) & mask).sum(1)
    # Exclude both-empty times from IoU; report them separately.
    nonempty = union > 0
    return dict(n=int(mask.sum()),positives=int(yy.sum()),prevalence=prevalence,ap=ap,
                ap_over_prevalence=ap/prevalence if ap is not None and prevalence>0 else None,
                f1=float(f1_score(yy,pred,zero_division=0)),precision=float(precision_score(yy,pred,zero_division=0)),
                recall=float(recall_score(yy,pred,zero_division=0)),brier=float(np.mean((pp-yy)**2)),
                false_positives=int((pred & ~yy).sum()),cutoff=cutoff,
                nonempty_set_iou=float((inter[nonempty]/union[nonempty]).mean()) if nonempty.any() else None,
                both_empty_times=int(((union==0)&(mask.sum(1)>0)).sum()))


def event_alarm_scores(data, idx, definition, p, mask, cutoff):
    """One-to-one forward matching; denominator is events reachable from eligible origins."""
    onset = data.onsets[definition]
    matched, alarms, eligible_events, lead = 0,0,0,[]
    for n in range(data.n):
        reachable = set()
        for t in idx[mask[:,n]]:
            reachable.update((t+1+np.flatnonzero(onset[t+1:t+HORIZON+1,n])).tolist())
        eligible_events += len(reachable)
        used = set()
        last_alarm = -HORIZON-1
        for j,t in enumerate(idx):
            if not mask[j,n] or p[j,n] < cutoff or t-last_alarm < HORIZON:
                continue
            alarms += 1; last_alarm=t
            candidates = sorted(e for e in reachable if t<e<=t+HORIZON and e not in used)
            if candidates:
                used.add(candidates[0]); matched+=1; lead.append((candidates[0]-t)*5)
    precision = matched/alarms if alarms else 0
    recall = matched/eligible_events if eligible_events else 0
    return dict(alarms=alarms,reachable_events=eligible_events,matched_events=matched,
                event_precision=precision,event_recall=recall,
                event_f1=2*precision*recall/(precision+recall) if precision+recall else 0,
                median_lead_minutes=float(np.median(lead)) if lead else None,
                false_alarms_per_eligible_node_day=(alarms-matched)/(mask.sum()*15/1440) if mask.any() else None)

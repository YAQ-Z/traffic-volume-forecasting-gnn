"""Predeclared small experiments; 2024 is reserved and not evaluated here."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor,RandomForestClassifier
from threadpoolctl import threadpool_limits
from core import calendar_groups,fit_thresholds,features,split_origins,pick_threshold,metrics

ROOT=Path(__file__).resolve().parents[1]
CONFIGS={
 'hourly_recent':dict(resolution='hourly',start='2021-01-01',train_end='2023-01-01',val_end='2023-07-01',end='2024-01-01',horizons=[1,3,6]),
 'hourly_historical':dict(resolution='hourly',start='2017-01-01',train_end='2019-01-01',val_end='2019-07-01',end='2020-01-01',horizons=[1,3,6]),
 'daily_long':dict(resolution='daily',start='2012-04-05',train_end='2021-01-01',val_end='2022-01-01',end='2024-01-01',horizons=[1,3,7]),
}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',choices=CONFIGS,required=True)
    parser.add_argument('--mask',choices=['strict','complete'],default='strict')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--train-origins',type=int,default=1000)
    parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--skip-neural',action='store_true')
    parser.add_argument('--neural-only',action='store_true')
    parser.add_argument('--tag',default='')
    args=parser.parse_args()
    cfg=CONFIGS[args.config]
    if args.tag and not all(c.isalnum() or c=='_' for c in args.tag):
        raise ValueError('Tag must contain only letters, numbers, and underscores')
    out=ROOT/'results'/(f'{args.config}_{args.mask}_seed{args.seed}'+(f'_{args.tag}' if args.tag else ''))
    out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.csv').exists():
        raise FileExistsError(f'{out} already completed; use a different seed or archive the run')
    begin=time.time()
    rng=np.random.default_rng(args.seed)
    z=np.load(ROOT/f'data/processed/{cfg["resolution"]}.npz')
    daily=cfg['resolution']=='daily';period=7 if daily else 168
    buffer=35 if daily else 8
    take=(z['times']>=np.datetime64(cfg['start'])-np.timedelta64(buffer,'D')) & (z['times']<np.datetime64(cfg['end']))
    values=z['values'][take];valid=z['valid' if args.mask=='strict' else 'complete'][take]
    times=z['times'][take]
    train_idx=np.flatnonzero((times>=np.datetime64(cfg['start'])) & (times<np.datetime64(cfg['train_end'])))
    # Node selection depends ONLY on training availability.
    keep=valid[train_idx].mean(0)>=.8
    values=values[:,keep];valid=valid[:,keep];sensors=z['sensors'][keep]
    x,mean,scale,adj,lookback=features(values,valid,times,train_idx,daily)
    groups=calendar_groups(times,daily)
    definitions=['absolute','relative'];hs=cfg['horizons'];H=len(hs)
    tables=[fit_thresholds(values,valid,groups,train_idx,kind=k) for k in definitions]
    labels=np.stack([values>q[groups] for q in tables],axis=-1)
    # Known current state and known future-calendar thresholds are given to ALL models.
    extras=[labels.astype(np.float32)]
    for h in hs:
        g=np.roll(groups,-h)
        extras.append(np.stack([(np.log1p(q[g])-mean)/scale for q in tables],-1))
        old=np.arange(len(times))+h-period
        safe=np.clip(old,0,len(times)-1)
        oldvalue=np.where(valid[safe],values[safe],np.expm1(mean))
        extras.append(((np.log1p(oldvalue)-mean)/scale)[...,None])
    x=np.concatenate([x,*extras],axis=-1).astype(np.float32)
    # Common origins across every horizon make sample budgets comparable.
    tr,va,ev=split_origins(times,cfg['start'],cfg['train_end'],cfg['val_end'],cfg['end'],max(hs),lookback)
    tr=np.sort(rng.choice(tr,min(len(tr),args.train_origins),replace=False))
    if not len(va) or not len(ev):raise ValueError('Empty chronological split')
    y=np.zeros((*values.shape,len(definitions)*H),bool)
    masks=np.zeros_like(y)
    changes=np.zeros_like(y)
    ry=np.zeros((*values.shape,H),np.float32);rm=np.zeros_like(ry,bool)
    for hi,h in enumerate(hs):
        ry[:-h,:,hi]=(np.log1p(values[h:])-mean)/scale
        rm[:-h,:,hi]=valid[:-h]&valid[h:]
        for di in range(2):
            j=di*H+hi
            y[:-h,:,j]=labels[h:,:,di]
            masks[:-h,:,j]=valid[:-h]&valid[h:]
            changes[:-h,:,j]=labels[:-h,:,di]!=labels[h:,:,di]
    audit=dict(config=cfg,seed=args.seed,mask=args.mask,experiment_tag=args.tag or 'pilot',nodes=len(sensors),node_ids=sensors.tolist(),
               training_origin_count=len(tr),validation_origin_count=len(va),evaluation_origin_count=len(ev),
               candidate_nodes=int(len(keep)),node_selection='training valid fraction >= 0.8',
               training_sample_policy='same randomly sampled complete graph timestamps for all learned models',
               graph='positive training calendar-residual correlations, symmetric top-5, self loops, row normalized; not physical topology',
               label_quantile=.9,validation_selection='neural epoch by BCE; one probability threshold per task by validation hotspot F1',
               status='exploratory development holdout; 2024 untouched; single seed unless separately run',
               tasks=[dict(definition=definition,horizon=h,train_n=int(masks[tr,:,di*H+hi].sum()),
                           train_positive_rate=float(y[tr,:,di*H+hi][masks[tr,:,di*H+hi]].mean()))
                      for di,definition in enumerate(definitions) for hi,h in enumerate(hs)],
               hyperparameters=dict(logistic_C=1,forest_trees=60,forest_max_depth=12,hist_iterations=80,hist_max_leaf_nodes=15,neural_epochs=args.epochs,neural_width=32))
    np.savez_compressed(out/'design.npz',adjacency=adj,thresholds=np.stack(tables),train_origins=tr,validation_origins=va,evaluation_origins=ev,times=times,sensors=sensors)
    rows=[];examples={}
    def record(name,di,hi,pv,pe,flow_mae=None):
        j=di*H+hi
        threshold=pick_threshold(y[va,:,j],pv,masks[va,:,j])
        row=metrics(y[ev,:,j],np.clip(pe,0,1),labels[ev,:,di],masks[ev,:,j],threshold)
        row.update(model=name,definition=definitions[di],horizon=hs[hi],resolution=cfg['resolution'],config=args.config,seed=args.seed,mask=args.mask,experiment_tag=args.tag or 'pilot')
        if flow_mae is not None:row['flow_mae']=flow_mae
        rows.append(row)
        pd.DataFrame(rows).to_csv(out/'metrics_partial.csv',index=False)
        # Full probabilities for blockwise uncertainty / reproducible follow-up.
        examples[f'{name}_{di}_{hi}']=pe.astype(np.float16)
        print(f'{name:18s} {definitions[di]:8s} h={hs[hi]} AP={row["hotspot_ap"]:.3f} transition F1={row["transition_macro_f1"]:.3f}',flush=True)
    for hi,h in enumerate([] if args.neural_only else hs):
        for di,definition in enumerate(definitions):
            j=di*H+hi
            record('persistence',di,hi,labels[va,:,di].astype(float),labels[ev,:,di].astype(float))
            qs=tables[di]
            ps=[]
            for origins in [va,ev]:
                past=origins+h-period
                v=np.where(valid[past],values[past],np.expm1(mean))
                ps.append(expit((np.log1p(v)-np.log1p(qs[groups[origins+h]]))/scale))
            record('previous_week',di,hi,*ps)
        good=rm[tr,:,hi]
        reg=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=args.seed)
        with threadpool_limits(limits=2):
            reg.fit(x[tr][good],ry[tr,:,hi][good])
            rv=reg.predict(x[va].reshape(-1,x.shape[-1])).reshape(len(va),-1)
            re=reg.predict(x[ev].reshape(-1,x.shape[-1])).reshape(len(ev),-1)
        predicted_flow=np.expm1(np.clip(re*scale+mean,0,20))
        mae=float(np.abs(predicted_flow-values[ev+h])[rm[ev,:,hi]].mean())
        for di,definition in enumerate(definitions):
            j=di*H+hi
            qv=(np.log1p(tables[di][groups[va+h]])-mean)/scale
            qe=(np.log1p(tables[di][groups[ev+h]])-mean)/scale
            record('flow_first_hgb',di,hi,expit(rv-qv),expit(re-qe),mae)
            training_mask=masks[tr,:,j]
            xx=x[tr][training_mask];yy=y[tr,:,j][training_mask].astype(int)
            if len(np.unique(yy))<2:raise ValueError('Training target has only one class')
            models={
              'logistic':make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=250)),
              'random_forest':RandomForestClassifier(n_estimators=60,max_depth=12,min_samples_leaf=20,n_jobs=2,random_state=args.seed),
              'hist_boost':HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=args.seed),
            }
            for name,model in models.items():
                with threadpool_limits(limits=2):
                    model.fit(xx,yy)
                    pv=model.predict_proba(x[va].reshape(-1,x.shape[-1]))[:,1].reshape(len(va),-1)
                    pe=model.predict_proba(x[ev].reshape(-1,x.shape[-1]))[:,1].reshape(len(ev),-1)
                record(name,di,hi,pv,pe)
    if not args.skip_neural:
        import torch
        from models import fit_neural,predict
        (out/'checkpoints').mkdir(exist_ok=True)
        for kind in ['lag_mlp','lag_gnn','lag_gnn_joint']:
            model,history=fit_neural(x,y,masks,ry,rm,changes,adj,tr,va,kind,args.seed,args.epochs)
            pv,_=predict(model,x,va);pe,_=predict(model,x,ev)
            torch.save(model.state_dict(),out/'checkpoints'/f'{kind}.pt')
            (out/f'{kind}_training.json').write_text(json.dumps(history,indent=2))
            for di in range(2):
                for hi in range(H):
                    j=di*H+hi
                    record(kind,di,hi,pv[:,:,j],pe[:,:,j])
    np.savez_compressed(out/'predictions.npz',**examples,y=y[ev],mask=masks[ev],now=labels[ev],times=times[ev],sensors=sensors)
    audit['elapsed_seconds']=time.time()-begin
    (out/'run.json').write_text(json.dumps(audit,indent=2))
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    print('COMPLETE',out,'seconds',round(audit['elapsed_seconds'],1),flush=True)


if __name__=='__main__':main()

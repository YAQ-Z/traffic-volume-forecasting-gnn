"""AI-generated reproducible A+B pilot. See reports/s04_ab_protocol.md."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from s04_data import ROOT, OUT, prepare, TRAIN_END, VAL_END, END
from s04_core import (ExperimentData, DEFINITIONS, LOOKAHEAD, HISTORY, event_states,
                       choose_cutoff, scores, event_alarm_scores)
from s04_models import fit, predict


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))


def audit(data,out):
    label_rows=[]
    for name,idx in data.splits.items():
        y,mask,exp=data.labels(idx)
        for k,definition in enumerate(DEFINITIONS):
            for task,head,m in [('state',2*k,mask[...,2*k]),('onset',2*k+1,mask[...,2*k+1]),('expansion',2*k+1,exp[...,k])]:
                label_rows.append(dict(split=name,definition=definition,task=task,origins=len(idx),
                    eligible=int(m.sum()),positive=int(y[...,head][m].sum()),
                    prevalence=float(y[...,head][m].mean()) if m.any() else 0))
    pd.DataFrame(label_rows).to_csv(out/'label_audit.csv',index=False)
    episode_rows=[]
    for k,definition in enumerate(DEFINITIONS):
        for split,a,b in [('train','2023-01-01',TRAIN_END),('validation',TRAIN_END,VAL_END),('development',VAL_END,END)]:
            start,end=data.times.searchsorted(a),data.times.searchsorted(b)
            durations=[];censored=0
            for node in range(data.n):
                for onset in np.flatnonzero(data.onsets[k][start:end,node])+start:
                    confirmed=onset+2
                    if confirmed>=end: censored+=1;continue
                    after=np.flatnonzero(~data.states[k][confirmed:end,node])
                    if not len(after): censored+=1;continue
                    finish=confirmed+after[0]
                    if not data.known[k][finish,node]: censored+=1;continue
                    durations.append((finish-onset)*5)
            episode_rows.append(dict(definition=definition,split=split,completed_episodes=len(durations),
                right_censored_episodes=censored,median_duration_minutes=float(np.median(durations)) if durations else None,
                p90_duration_minutes=float(np.quantile(durations,.9)) if durations else None))
    pd.DataFrame(episode_rows).to_csv(out/'episode_audit.csv',index=False)
    sensitivity=[]
    for k,definition in enumerate(DEFINITIONS):
        relaxed=event_states(data.high[k],data.log<=data.low_thresholds[k][data.groups],data.relaxed_valid,
                             exit_steps=2 if k==2 else 1)
        for split,idx in data.splits.items():
            sensitivity.append(dict(definition=definition,split=split,
                positive_proxy_confirmed_fraction=float(data.states[k][idx].mean()),
                zero_retaining_confirmed_fraction=float(relaxed[0][idx].mean()),
                note='Same frozen positive-proxy training thresholds; descriptive sensitivity, not model rerun'))
    pd.DataFrame(sensitivity).to_csv(out/'zero_policy_sensitivity.csv',index=False)
    graph_rows=[]
    for name,a in data.graphs.items():
        if name in ['rolling','attention','adaptive_static']: continue
        edges=a>0
        graph_rows.append(dict(graph=name,edges=int(edges.sum()),mean_in_degree=float(edges.sum(1).mean()),
            mean_edge_km=float(data.distance[edges].mean()),p90_edge_km=float(np.quantile(data.distance[edges],.9)),
            reciprocal_fraction=float((edges & edges.T).sum()/max(edges.sum(),1)),
            geo_edge_overlap=float((edges & (data.graphs['geo']>0)).sum()/max(edges.sum(),1))))
    pd.DataFrame(graph_rows).to_csv(out/'graph_audit.csv',index=False)
    np.savez_compressed(out/'graphs.npz',**data.graphs,edge_lags=data.edge_lags,distance=data.distance,
                        candidates=data.candidates,ids=data.ids,coords=data.coords)
    np.savez_compressed(out/'label_references.npz',profile=data.profile,thresholds=np.stack(data.thresholds),
                        low_thresholds=np.stack(data.low_thresholds),mean=data.mean,scale=data.scale)


def evaluate(data,dest,model_name,seed,predictions,extra):
    rows=[]
    vi=data.splits['validation'];vy,vm,ve=data.labels(vi)
    cutoffs=[choose_cutoff(vy[...,j],predictions['validation'][...,j],vm[...,j]) for j in range(6)]
    expansion_cuts=[choose_cutoff(vy[...,2*k+1],predictions['validation'][...,2*k+1],ve[...,k]) for k in range(3)]
    for split,prob in predictions.items():
        idx=data.splits[split];y,mask,exp=data.labels(idx)
        np.savez_compressed(dest/f'{split}_predictions.npz',probabilities=prob.astype('float32'),origins=idx)
        for k,definition in enumerate(DEFINITIONS):
            for task,head,m,cut in [('state',2*k,mask[...,2*k],cutoffs[2*k]),
                                   ('onset',2*k+1,mask[...,2*k+1],cutoffs[2*k+1]),
                                   ('expansion',2*k+1,exp[...,k],expansion_cuts[k])]:
                r=dict(model=model_name,seed=seed,split=split,definition=definition,task=task,
                       **scores(y[...,head],prob[...,head],m,cut))
                if task=='onset':
                    r.update(event_alarm_scores(data,idx,k,prob[...,head],m,cut))
                rows.append(r)
    pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
    write_json(dest/'completed.json',dict(model=model_name,seed=seed,cutoffs=cutoffs,expansion_cutoffs=expansion_cuts,**extra))


def classical_features(x,data,spatial=False):
    # Same local information as neural models; optionally append geographic averages.
    if spatial:
        return np.concatenate([x,np.einsum('ij,bjf->bif',data.graphs['geo'],x[..., [0,1,3,6,12,24,48,49,54,55,57,58,60,61]])],axis=-1)
    return x


def run_baselines(data,out,seed,train_idx,tx,vx,ex):
    y,mask,_=data.labels(train_idx)
    for kind in ['calendar_rate','margin','logistic','histgb','random_forest','histgb_geo']:
        dest=out/f'{kind}_seed{seed}'
        if (dest/'completed.json').exists(): continue
        dest.mkdir(exist_ok=True)
        started=time.time();print(f'Start baseline {kind}',flush=True)
        predictions={}
        if kind in ['calendar_rate','margin']:
            for split in ['validation','development']:
                idx=data.splits[split]
                p=np.zeros((len(idx),data.n,6),'float32')
                for head in range(6):
                    k=head//2
                    if kind=='margin':
                        margin=(data.log[idx]-data.thresholds[k][data.groups[idx]])/data.scale
                        p[...,head]=1/(1+np.exp(-np.clip(margin,-20,20)))
                    else:
                        # Node × calendar frequencies with training-count shrinkage.
                        overall=(y[...,head]*mask[...,head]).sum(0)/(mask[...,head].sum(0).clip(1))
                        table=np.zeros((48,data.n),'float32')
                        for g in range(48):
                            sel=data.groups[train_idx]==g
                            count=mask[sel,...,head].sum(0)
                            table[g]=((y[sel,...,head]*mask[sel,...,head]).sum(0)+20*overall)/(count+20)
                        p[...,head]=table[data.groups[idx]]
                predictions[split]=p
        else:
            spatial=kind=='histgb_geo'
            train=classical_features(tx,data,spatial).reshape(-1,classical_features(tx[:1],data,spatial).shape[-1])
            validation=classical_features(vx,data,spatial)
            development=classical_features(ex,data,spatial)
            vp=[];ep=[];models=[]
            for head in range(6):
                eligible=np.flatnonzero(mask[...,head].ravel())
                rng=np.random.default_rng(seed+head)
                chosen=rng.choice(eligible,min(60000,len(eligible)),replace=False)
                labels=y[...,head].ravel()[chosen]
                if kind=='logistic':
                    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=250,C=.1))
                elif kind=='random_forest':
                    model=RandomForestClassifier(n_estimators=80,max_depth=12,min_samples_leaf=20,n_jobs=2,random_state=seed)
                else:
                    # No randomized internal validation split; fixed iteration budget.
                    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=30,
                        learning_rate=.08,l2_regularization=1,early_stopping=False,random_state=seed)
                if len(np.unique(labels))<2:
                    raise ValueError('Insufficient positive examples for baseline training')
                model.fit(train[chosen],labels)
                vp.append(model.predict_proba(validation.reshape(-1,train.shape[-1]))[:,1].reshape(validation.shape[:2]))
                ep.append(model.predict_proba(development.reshape(-1,train.shape[-1]))[:,1].reshape(development.shape[:2]))
                models.append(model)
            predictions={'validation':np.stack(vp,-1),'development':np.stack(ep,-1)}
            joblib.dump(models,dest/'models.joblib',compress=3)
        evaluate(data,dest,kind,seed,predictions,dict(seconds=time.time()-started,kind='baseline'))
        print(f'Completed {kind}: {time.time()-started:.1f}s',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',default='s04_ab_study_v1')
    parser.add_argument('--epochs',type=int,default=25)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43])
    parser.add_argument('--kinds',nargs='+',default=['self','geo','corr','fusion','lag','random','rolling','adaptive_static','attention'])
    parser.add_argument('--skip-baselines',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    out=ROOT/'results'/args.tag;out.mkdir(parents=True,exist_ok=True)
    data=ExperimentData(prepare())
    audit(data,out)
    # Persist code fingerprints with the run. Resume only identical experimental code.
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('s04_*.py') if p.name!='s04_report.py'}
    config=dict(epochs=args.epochs,nodes=data.n,horizon_slots=6,confirmation_slots=3,origin_stride=3,
                source_audit=json.loads((OUT/'audit.json').read_text()),code_sha256=hashes)
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text()) != config:
            raise ValueError('Run config/code changed. Use a new --tag to preserve existing evidence.')
    else: write_json(out/'config.json',config)
    vi,ei=data.splits['validation'],data.splits['development']
    vx,ex=data.features(vi),data.features(ei)
    # Save immutable common target masks once, not one copy per model.
    for split in ['validation','development']:
        idx=data.splits[split];y,m,e=data.labels(idx)
        np.savez_compressed(out/f'{split}_targets.npz',y=y,mask=m,expansion=e,origins=idx,times=data.times[idx].to_numpy())
    for seed in args.seeds:
        train_idx=np.sort(np.random.default_rng(seed).choice(data.splits['train'],min(2400,len(data.splits['train'])),replace=False))
        np.save(out/f'train_origins_seed{seed}.npy',train_idx)
        tx=data.features(train_idx)
        if seed==args.seeds[0] and not args.skip_baselines:
            run_baselines(data,out,seed,train_idx,tx,vx,ex)
        for kind in args.kinds:
            dest=out/f'{kind}_seed{seed}'
            if (dest/'completed.json').exists(): continue
            dest.mkdir(exist_ok=True);started=time.time()
            model,history,best_epoch=fit(data,kind,seed,train_idx,vi,args.epochs,tx,vx)
            pd.DataFrame(history).to_csv(dest/'learning_curve.csv',index=False)
            torch.save(model.state_dict(),dest/'model.pt')
            predictions={'validation':predict(model,data,vi,vx),'development':predict(model,data,ei,ex)}
            # Quantify time variation on past-only validation inputs.
            sample=torch.from_numpy(vx[::max(1,len(vx)//32)])
            with torch.no_grad():
                adj=model.adjacency(sample,model.encoder(sample)).numpy()
            dynamic_diag=dict(mean_edge_weight_std_over_time=float(adj.std(0).mean()) if adj.ndim==3 else 0,
                              mean_support_size=float((adj>0).sum(-1).mean()))
            np.savez_compressed(dest/'adjacency_samples.npz',adjacency=adj)
            evaluate(data,dest,kind,seed,predictions,dict(seconds=time.time()-started,best_epoch=best_epoch,
                parameters=sum(p.numel() for p in model.parameters()),kind='neural',graph_diagnostics=dynamic_diag))
            print(f'Completed {kind} seed={seed}: {time.time()-started:.1f}s',flush=True)
    frames=[pd.read_csv(p) for p in out.glob('*/metrics.csv')]
    pd.concat(frames,ignore_index=True).to_csv(out/'all_metrics.csv',index=False)
    print(f'Finished {out}',flush=True)


if __name__=='__main__':
    main()

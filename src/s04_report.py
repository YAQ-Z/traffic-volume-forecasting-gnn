"""AI-generated standalone scientific figures and auditable pilot report."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
from s04_data import ROOT, OUT
from s04_core import DEFINITIONS

ORDER=['calendar_rate','margin','logistic','random_forest','histgb','histgb_geo',
       'self','geo','corr','fusion','lag','random','rolling','adaptive_static','attention']
NAMES={'calendar_rate':'Calendar frequency','margin':'Threshold margin','logistic':'Logistic regression',
       'random_forest':'Random forest','histgb':'Gradient boosting','histgb_geo':'Boosting + neighbors',
       'self':'No graph (self)','geo':'Fixed geography','corr':'Fixed correlation','fusion':'Fixed fusion',
       'lag':'Fixed lagged fusion','random':'Random neighbors','rolling':'Dynamic rolling correlation',
       'adaptive_static':'Learned static graph','attention':'Dynamic attention'}


def markdown(frame):
    # No optional tabulate dependency needed.
    cols=frame.columns.tolist()
    lines=['| '+' | '.join(map(str,cols))+' |','| '+' | '.join(['---']*len(cols))+' |']
    for row in frame.itertuples(index=False,name=None):
        lines.append('| '+' | '.join('—' if pd.isna(v) else f'{v:.4f}' if isinstance(v,float) else str(v) for v in row)+' |')
    return '\n'.join(lines)


def daily_comparison(folder,metrics):
    """Paired contiguous-day resampling; statistic = mean daily AP difference.

    Not a confidence interval for pooled AP. Seed variability is reported separately.
    """
    target=np.load(folder/'development_targets.npz')
    days=pd.DatetimeIndex(target['times']).normalize()
    labels=target['y']; masks=target['mask']; expansion=target['expansion']
    rows=[]
    for seed in [42,43]:
        base_path=folder/f'self_seed{seed}/development_predictions.npz'
        if not base_path.exists(): continue
        baseline=np.load(base_path)['probabilities']
        for name in ['geo','corr','fusion','lag','random','rolling','adaptive_static','attention']:
            pred_path=folder/f'{name}_seed{seed}/development_predictions.npz'
            if not pred_path.exists(): continue
            pred=np.load(pred_path)['probabilities']
            for k,definition in enumerate(DEFINITIONS):
                for task in ['onset','expansion']:
                    head=2*k+1
                    m=masks[...,head] if task=='onset' else expansion[...,k]
                    differences=[]
                    for day in days.unique():
                        sel=days==day; yy=labels[sel,...,head][m[sel]]
                        if not len(yy) or not yy.any() or yy.all(): continue
                        differences.append(average_precision_score(yy,pred[sel,...,head][m[sel]])-
                                           average_precision_score(yy,baseline[sel,...,head][m[sel]]))
                    diff=np.asarray(differences)
                    rng=np.random.default_rng(480)
                    boot=rng.choice(diff,size=(2000,len(diff)),replace=True).mean(1)
                    rows.append(dict(model=name,seed=seed,definition=definition,task=task,days=len(diff),
                        mean_daily_ap_difference=float(diff.mean()),ci_low=float(np.quantile(boot,.025)),
                        ci_high=float(np.quantile(boot,.975)),positive_day_fraction=float((diff>0).mean())))
    result=pd.DataFrame(rows)
    result.to_csv(folder/'paired_day_ap_differences.csv',index=False)
    return result


def figures(folder,metrics):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    graph=np.load(folder/'graphs.npz')
    coords=graph['coords']
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),sharex=True,sharey=True)
    for ax,key in zip(axes,['geo','corr','fusion']):
        a=graph[key]
        for i,j in zip(*np.where(a>0)):
            ax.plot(coords[[i,j],1],coords[[i,j],0],color='#426b97',alpha=.10,lw=.55)
        ax.scatter(coords[:,1],coords[:,0],s=10,c='#e28535',zorder=3)
        ax.set(title=NAMES[key],xlabel='Longitude');ax.set_aspect(1/np.cos(np.deg2rad(37.36)))
    axes[0].set_ylabel('Latitude')
    fig.suptitle('Same 128 stations; 8 incoming neighbors per node (not road topology)')
    fig.tight_layout();fig.savefig(folder/'graph_comparison.png',dpi=170);plt.close(fig)
    labels=pd.read_csv(folder/'label_audit.csv')
    episodes=pd.read_csv(folder/'episode_audit.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for k,name in enumerate(DEFINITIONS):
        p=labels[(labels.definition==name)&(labels.task=='onset')].set_index('split')
        axes[0].plot(['Jan-Feb','March','April'],[p.loc[s,'prevalence']*100 for s in ['train','validation','development']],marker='o',label=name)
        e=episodes[episodes.definition==name].set_index('split')
        axes[1].plot(['Jan-Feb','March','April'],[e.loc[s,'median_duration_minutes'] for s in ['train','validation','development']],marker='o',label=name)
    axes[0].set(ylabel='Onset-positive windows (%)',title='Frozen thresholds reveal prevalence drift')
    axes[1].set(ylabel='Median completed episode (minutes)',title='Definition changes event duration')
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(folder/'label_comparison.png',dpi=170);plt.close(fig)
    # Predetermined validation morning, not a best-looking model/evaluation example.
    target=np.load(folder/'validation_targets.npz')
    target_times=pd.DatetimeIndex(target['times'])+pd.Timedelta(minutes=30)
    snapshot_times=pd.date_range('2023-03-06 07:00',periods=4,freq='30min')
    fig,axes=plt.subplots(3,4,figsize=(12,8),sharex=True,sharey=True)
    for k,definition in enumerate(DEFINITIONS):
        for col,when in enumerate(snapshot_times):
            j=int(np.flatnonzero(target_times==when)[0]);ax=axes[k,col]
            hot=target['y'][j,:,2*k];valid=target['mask'][j,:,2*k]
            # Draw hot points last so an overlapping non-hot station cannot hide them.
            for select,color in [(~valid,'#dddddd'),(valid & ~hot,'#346a93'),(valid & hot,'#d8432e')]:
                ax.scatter(coords[select,1],coords[select,0],s=17,c=color)
            ax.ticklabel_format(axis='x',style='plain',useOffset=False)
            ax.set_aspect(1/np.cos(np.deg2rad(37.36)))
            if k==0:ax.set_title(when.strftime('%H:%M'))
            if col==0:ax.set_ylabel(definition+'\nLatitude')
            if k==2:ax.set_xlabel('Longitude')
    fig.suptitle('Fixed validation example: 2023-03-06 (timestamps as supplied)\nRed: at least one confirmed hot station at location; blue: not hot; gray: excluded')
    fig.tight_layout();fig.savefig(folder/'hotspot_definition_snapshots.png',dpi=170);plt.close(fig)
    dev=metrics[(metrics.split=='development')&(metrics.task=='onset')]
    table=dev.groupby(['model','definition']).ap.mean().unstack().reindex(index=ORDER,columns=DEFINITIONS)
    table=table.dropna(how='all')
    fig,ax=plt.subplots(figsize=(8,7))
    im=ax.imshow(table.to_numpy(),aspect='auto',cmap='YlGnBu',vmin=0,vmax=max(.5,table.max().max()))
    ax.set_xticks(range(3),DEFINITIONS,rotation=15,ha='right')
    ax.set_yticks(range(len(table)),[NAMES[k] for k in table.index])
    for i in range(len(table)):
        for j in range(3):
            v=table.iloc[i,j]
            if np.isfinite(v): ax.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if v>.65*max(.5,table.max().max()) else 'black')
    ax.set_title('April development: 30-minute onset average precision\nNeural: mean of two seeds; classical: one seed')
    fig.colorbar(im,ax=ax,label='Average precision');fig.tight_layout();fig.savefig(folder/'onset_ap.png',dpi=170);plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tag',default='s04_ab_pilot_v1')
    parser.add_argument('--baseline-tag',default=None)
    args=parser.parse_args()
    folder=ROOT/'results'/args.tag
    files=list(folder.glob('*/metrics.csv'))
    metrics=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    baseline_folder=ROOT/'results'/args.baseline_tag if args.baseline_tag else None
    if baseline_folder:
        old=json.loads((baseline_folder/'config.json').read_text())
        new=json.loads((folder/'config.json').read_text())
        for key in ['source_audit','nodes','horizon_slots','confirmation_slots','origin_stride','code_sha256']:
            assert old[key]==new[key], f'Baseline reuse mismatch: {key}'
        np.testing.assert_array_equal(np.load(baseline_folder/'train_origins_seed42.npy'),np.load(folder/'train_origins_seed42.npy'))
        reused=[pd.read_csv(baseline_folder/f'{k}_seed42/metrics.csv') for k in ORDER[:6]]
        metrics=pd.concat([metrics,*reused],ignore_index=True)
    metrics.to_csv(folder/'all_metrics.csv',index=False)
    if not all((folder/f'{name}_seed{seed}/completed.json').exists() for name in ORDER[6:] for seed in [42,43]):
        raise ValueError('Neural experiments incomplete; do not label report complete')
    uncertainty=daily_comparison(folder,metrics)
    figures(folder,metrics)
    dev=metrics[metrics.split=='development']
    summaries=[]
    for task in ['state','onset','expansion']:
        t=dev[dev.task==task].groupby(['model','definition']).ap.agg(['mean','std','count']).reset_index()
        t['task']=task;summaries.append(t)
    summary=pd.concat(summaries,ignore_index=True)
    summary.to_csv(folder/'ap_summary.csv',index=False)
    audit=json.loads((OUT/'audit.json').read_text())
    nodes=pd.read_csv(OUT/'nodes.csv')
    series=np.load(OUT/'series.npz')
    missing_slots=(~np.isfinite(series['values'])).any(1)
    missing_times=pd.DatetimeIndex(series['times'][missing_slots])
    supplemental=dict(unique_coordinate_pairs=len(nodes.drop_duplicates(['dated_lat','dated_lon'])),
        nodes_sharing_coordinates=int(nodes.duplicated(['dated_lat','dated_lon'],keep=False).sum()),
        nonfinite_slots=int(missing_slots.sum()),
        first_nonfinite_time=str(missing_times.min()),last_nonfinite_time=str(missing_times.max()))
    (folder/'supplemental_data_audit.json').write_text(json.dumps(supplemental,indent=2))
    labels=pd.read_csv(folder/'label_audit.csv')
    episodes=pd.read_csv(folder/'episode_audit.csv')
    meta=[]
    metadata_files=list(folder.glob('*/completed.json'))
    if baseline_folder: metadata_files += [baseline_folder/f'{k}_seed42/completed.json' for k in ORDER[:6]]
    for p in metadata_files:
        d=json.loads(p.read_text());meta.append(dict(model=d['model'],seed=d['seed'],seconds=d['seconds'],
            best_epoch=d.get('best_epoch'),parameters=d.get('parameters'),**d.get('graph_diagnostics',{})))
    meta=pd.DataFrame(meta);meta.to_csv(folder/'training_summary.csv',index=False)
    budget=json.loads((folder/'config.json').read_text())['epochs']
    lines = ["# District 4 hotspot experiments", "", f"Training budget: {budget} epochs.", "",
             "## Coverage", "", markdown(pd.DataFrame(audit['split_quality']).T.reset_index()), "",
             "## Hotspot onset", "", markdown(labels[labels.task=='onset']), "",
             "## Episodes", "", markdown(episodes), "", "## Graphs", "",
             markdown(pd.read_csv(folder/'graph_audit.csv')), "", "## Development average precision", ""]
    for task in ['onset','expansion','state']:
        table=summary[summary.task==task].pivot(index='model',columns='definition',values='mean').reindex(index=ORDER,columns=DEFINITIONS)
        lines.extend([f'### {task}', '',markdown(table.reset_index()),''])
    lines.extend(["## Paired daily differences", "", markdown(uncertainty[uncertainty.definition=='calendar_hysteresis']),
                  "", "## Fitting times and selected epochs", "", markdown(meta), ""])
    report=ROOT/'reports'/f'{args.tag}_results.md';report.write_text('\n'.join(lines))
    print(report)
    print(summary[summary.task=='onset'].pivot(index='model',columns='definition',values='mean').reindex(ORDER).to_string())


if __name__=='__main__': main()

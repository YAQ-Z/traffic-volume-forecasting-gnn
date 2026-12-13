"""Create research notes, diagnostic plots and paired week-block uncertainty."""
from pathlib import Path
import json
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'.cache/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parents[1]


def markdown(df):
    def fmt(v):
        if isinstance(v,(float,np.floating)):return f'{v:.3f}'
        return str(v)
    return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))


def macro_f1(cm):
    tp=np.diagonal(cm,axis1=-2,axis2=-1)
    den=cm.sum(-1)+cm.sum(-2)
    return np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den>0).mean(-1)


def block_confusions(y,p,now,mask,cut,times):
    days=pd.DatetimeIndex(times).normalize()
    blocks=((days-days[0]).days.to_numpy()//7).astype(int)
    truth=2*now.astype(int)+y.astype(int)
    pred=2*now.astype(int)+(p>=cut).astype(int)
    cm=np.zeros((blocks.max()+1,4,4),int)
    b=np.broadcast_to(blocks[:,None],mask.shape)
    np.add.at(cm,(b[mask],truth[mask],pred[mask]),1)
    return cm


def main():
    dirs=sorted(p.parent for p in (ROOT/'results').glob('*/metrics.csv'))
    tables=[pd.read_csv(d/'metrics.csv') for d in dirs]
    if not tables:raise RuntimeError('No completed experiments')
    allrows=pd.concat(tables,ignore_index=True)
    if 'experiment_tag' not in allrows:allrows['experiment_tag']='pilot'
    allrows['experiment_tag']=allrows['experiment_tag'].fillna('pilot')
    allrows.to_csv(ROOT/'results/all_metrics.csv',index=False)
    report=ROOT/'reports';report.mkdir(exist_ok=True)
    plots=report/'figures';plots.mkdir(exist_ok=True)
    runs=[json.loads((d/'run.json').read_text()) for d in dirs]
    notes = ["# Pilot hotspot experiments", "", "## Forecast origins by split", ""]
    counts=[]
    for d,r in zip(dirs,runs):
        counts.append(dict(run=d.name,nodes=r['nodes'],train_origins=r['training_origin_count'],validation_origins=r['validation_origin_count'],evaluation_origins=r['evaluation_origin_count'],seconds=round(r['elapsed_seconds'],1)))
    notes += [markdown(pd.DataFrame(counts)), "", "## Three-step forecasts", ""]
    for config in allrows.config.unique():
        for definition in ['absolute','relative']:
            subset=allrows[(allrows.config==config)&(allrows.definition==definition)&(allrows.horizon==3)&(allrows['mask']=='strict')&(allrows.experiment_tag=='pilot')]
            if not len(subset):continue
            notes += [f"### {config} / {definition}", "", f"Positive fraction: {subset.positive_rate.mean():.1%}", ""]
            cols=['hotspot_ap','hotspot_f1','transition_macro_f1','emergence_ap','dissipation_ap']
            avg=subset.groupby('model')[cols].mean().round(3).reset_index()
            notes += [markdown(avg),'']
    extended=allrows[allrows.experiment_tag!='pilot']
    if len(extended):
        notes += ["## Longer training runs", "",
                  markdown(extended[extended.horizon==3][['experiment_tag','model','definition','hotspot_ap','hotspot_f1','transition_macro_f1']]),'']
    notes += ["## Sensitivity to zero counts", ""]
    sensitive=allrows[(allrows.config=='daily_long')&(allrows.seed==42)&(allrows.horizon==3)&allrows.model.isin(['previous_week','hist_boost','flow_first_hgb'])]
    notes += [markdown(sensitive[['mask','definition','model','n','positive_rate','hotspot_ap','transition_macro_f1']]),'']
    # First-seed representative plots; don't choose a time window for a flattering fit.
    base=ROOT/'results/hourly_recent_strict_seed42'
    if (base/'metrics.csv').exists():
        m=pd.read_csv(base/'metrics.csv')
        fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
        for ax,definition in zip(axes,['absolute','relative']):
            s=m[(m.definition==definition)&(m.horizon==3)].sort_values('hotspot_ap')
            ax.barh(s.model,s.hotspot_ap,color='#426b95')
            ax.axvline(s.positive_rate.iloc[0],ls='--',color='#c75b43',label='Positive prevalence')
            ax.set(xlim=(0,1),xlabel='Average precision',title=f'{definition}: 3-hour hotspot prediction')
            ax.legend(fontsize=8)
        fig.savefig(plots/'hourly_recent_average_precision.png',dpi=160);plt.close(fig)
        z=np.load(base/'predictions.npz')
        # first seven days, all retained sensors, fixed ordering (not selected by performance)
        take=np.arange(min(24*7,len(z['times'])))
        y=z['y'][take,:,4];mask=z['mask'][take,:,4]
        fig,axes=plt.subplots(3,1,figsize=(13,8),sharex=True,layout='constrained')
        names=['Observed hotspot at t+3h','hist_boost','lag_gnn_joint']
        for ax,name in zip(axes,names):
            if name.startswith('Observed'):v=y
            else:
                row=m[(m.model==name)&(m.definition=='relative')&(m.horizon==3)].iloc[0]
                v=z[f'{name}_1_1'][take]>=row.threshold
            cmap=plt.get_cmap('Blues').copy();cmap.set_bad('#999999')
            ax.imshow(np.where(mask,v,np.nan).T,aspect='auto',interpolation='nearest',vmin=0,vmax=1,cmap=cmap)
            ax.set(title=name,ylabel='Sensor index')
        axes[-1].set_xlabel('Forecast origin hour in first evaluation week (not a geographic map)')
        axes[0].legend(handles=[Patch(color=cmap(0.),label='Not hot'),Patch(color=cmap(1.),label='Hot'),Patch(color='#999999',label='Unknown')],loc='upper right',ncol=3,fontsize=8)
        fig.savefig(plots/'hotspot_time_example.png',dpi=160);plt.close(fig)
        # Paired uncertainty conditional on a fitted model, approximate float16 stored scores.
        rng=np.random.default_rng(42);cis=[]
        for di,definition in enumerate(['absolute','relative']):
            j=di*3+1
            cm={}
            for model in ['lag_gnn_joint','lag_gnn','lag_mlp','hist_boost','flow_first_hgb']:
                row=m[(m.model==model)&(m.definition==definition)&(m.horizon==3)].iloc[0]
                cm[model]=block_confusions(z['y'][:,:,j],z[f'{model}_{di}_1'],z['now'][:,:,di],z['mask'][:,:,j],row.threshold,z['times'])
            n=len(cm['lag_gnn_joint'])
            draws=rng.integers(0,n,size=(500,n))
            a=macro_f1(cm['lag_gnn_joint'][draws].sum(1))
            for baseline in ['lag_gnn','lag_mlp','hist_boost','flow_first_hgb']:
                b=macro_f1(cm[baseline][draws].sum(1));diff=a-b
                cis.append(dict(definition=definition,comparison=f'joint minus {baseline}',delta=float(macro_f1(cm['lag_gnn_joint'].sum(0))-macro_f1(cm[baseline].sum(0))),lo=float(np.quantile(diff,.025)),hi=float(np.quantile(diff,.975))))
        pd.DataFrame(cis).to_csv(ROOT/'results/paired_week_bootstrap.csv',index=False)
        notes += ["## Paired seven-day bootstrap", "", markdown(pd.DataFrame(cis)), "",
                  "![Average precision](figures/hourly_recent_average_precision.png)", "",
                  "![Hotspot sequence](figures/hotspot_time_example.png)", ""]
    extdir=ROOT/'results/hourly_recent_strict_seed42_extended60'
    if (extdir/'run.json').exists():
        fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
        for model in ['lag_mlp','lag_gnn','lag_gnn_joint']:
            curve=pd.DataFrame(json.loads((extdir/f'{model}_training.json').read_text()))
            ax.plot(curve.epoch,curve.validation_bce,label=model)
        ax.axvline(12,color='gray',ls='--',label='Initial budget')
        ax.set(xlabel='Epoch',ylabel='Validation BCE',title='Training-budget check on validation data')
        ax.legend();fig.savefig(plots/'validation_learning_curves.png',dpi=160);plt.close(fig)
        notes += ['![Validation learning curves](figures/validation_learning_curves.png)','']
    (report/'results_summary.md').write_text('\n'.join(notes))
    print('Wrote reports/results_summary.md and diagnostic figures')


if __name__=='__main__':main()

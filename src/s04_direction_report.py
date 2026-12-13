"""Render complete direction-experiment comparisons without selecting a winner."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from s04_data import ROOT

LABELS = {'self':'No neighbors', 'regional':'Regional mean', 'geo':'Geographic graph',
          'fusion':'Geography + correlation', 'road_geo':'Road + direction',
          'road_fusion':'Road + direction + correlation', 'matched_random':'Degree-matched random',
          'attention_geo':'Dynamic geographic attention', 'attention_road':'Dynamic road attention',
          'static_attention_road':'Static learned road graph', 'logistic':'Logistic regression',
          'histgb':'Gradient boosting', 'histgb_road':'Boosting + road summaries'}


def table(frame):
    cols=frame.columns.tolist()
    lines=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    for row in frame.itertuples(index=False,name=None):
        lines.append('| '+' | '.join(f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(lines)


def main():
    out=ROOT/'results/s04_direction_v1'
    allm=pd.read_csv(out/'all_metrics.csv')
    summary=pd.read_csv(out/'primary_summary.csv')
    daily=pd.read_csv(out/'all_daily_metrics.csv')
    main=summary.query("split == 'development'")
    order=list(LABELS)
    fig,axes=plt.subplots(1,3,figsize=(15,7),sharey=True,layout='constrained')
    task_titles=[('state','Hotspot state at +30 min'),('onset','Onset within 30 min'),
                 ('corridor_expansion','Onset near an active corridor hotspot')]
    for ax,(task,title) in zip(axes,task_titles):
        s=main[main.task.eq(task)].set_index('model').loc[order]
        colors=['#4c78a8' if not m.startswith(('histgb','logistic')) else '#777777' for m in order]
        for j,(_,r) in enumerate(s.iterrows()):
            ax.plot([r.ap_min,r.ap_max],[j,j],color=colors[j],linewidth=2)
            ax.scatter(r.ap_mean,j,c=colors[j],s=35,zorder=3)
        prevalence=float(s.prevalence.iloc[0])
        ax.axvline(prevalence,ls=':',c='#d35f40',label=f'Positive rate {prevalence:.3f}')
        ax.set_xlim(0,.85 if task=='state' else .55)
        ax.set_title(title,fontsize=10)
        ax.set_xlabel('Average precision (AP; not accuracy)')
        ax.grid(axis='x',alpha=.2)
        ax.legend(loc='lower right',fontsize=8)
    axes[0].set_yticks(range(len(order)),[LABELS[k] for k in order],fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle('S04: corrected 123-station development comparison\nJan-Feb train / March validation / April development; dots: means, lines: two-seed ranges',fontsize=12)
    fig.savefig(out/'direction_comparison.png',dpi=180)
    plt.close(fig)
    # Comparisons targeting the actual attribution question, in addition to self.
    rows=[]
    pairs=[('road_geo','geo'),('road_fusion','fusion'),('road_fusion','matched_random'),
           ('attention_road','attention_geo'),('attention_road','static_attention_road'),
           ('attention_road','regional'),('attention_geo','regional')]
    for split in ['validation','development']:
        for task in ['state','onset','corridor_expansion']:
            d=daily[(daily.split==split)&(daily.task==task)]
            for a,b in pairs:
                joined=d[d.model.eq(a)].merge(d[d.model.eq(b)],on=['seed','date'],suffixes=('_a','_b'))
                delta=joined.assign(diff=joined.ap_a-joined.ap_b).groupby('date')['diff'].mean().to_numpy()
                samples=np.random.default_rng(20261106).choice(delta,(2000,len(delta)),replace=True).mean(1)
                rows.append(dict(split=split,task=task,model=a,reference=b,mean_daily_ap_delta=delta.mean(),
                                 low=np.quantile(samples,.025),high=np.quantile(samples,.975)))
    comparisons=pd.DataFrame(rows)
    comparisons.to_csv(out/'attribution_comparisons.csv',index=False)

    audits=pd.read_csv(out/'metadata_audit.csv')
    labelaudit=pd.read_csv(out/'label_audit.csv')
    graph=pd.read_csv(out/'graph_audit.csv')
    primary=main.pivot(index='model',columns='task',values='ap_mean').loc[order]
    primary.columns = [c.replace('_', ' ').title() + ' AP' for c in primary.columns]
    primary=primary.reset_index()
    valid=summary.query("split == 'validation'").pivot(index='model',columns='task',values='ap_mean').loc[order].reset_index()
    alarm=allm.query("split=='development' and definition=='calendar_hysteresis' and task=='onset'").groupby('model')[['event_precision','event_recall','event_f1','median_lead_minutes']].mean().loc[order].reset_index()
    epochs=[]
    for p in sorted(out.glob('*/completed.json')):
        d=json.loads(p.read_text())
        if d['kind']=='neural':
            epochs.append({k:d[k] for k in ['model','seed','best_epoch','parameters','edge_weight_std','mean_degree']})
    pd.DataFrame(epochs).to_csv(out/'training_selection.csv',index=False)
    sections = [
        ("Excluded stations", audits.loc[~audits.retained, ['ID','Fwy','Dir','Type','coordinate_shift_km','anchor_km']]),
        ("Edges", graph), ("Development average precision", primary),
        ("Validation average precision", valid), ("Alarm metrics", alarm),
        ("Hotspot labels", labelaudit.query("definition=='calendar_hysteresis'")),
        ("Paired corridor comparisons", comparisons.query("split=='development' and task=='corridor_expansion'")),
    ]
    event_path = ROOT / "results/s04_event_definition_audit/definition_sensitivity.csv"
    if event_path.exists():
        sections.append(("Threshold sensitivity", pd.read_csv(event_path)))
    note = "# District 4 directional graph experiments\n"
    for title, frame in sections:
        note += f"\n## {title}\n\n{table(frame)}\n"
    (ROOT/'reports/s04_direction_results.md').write_text(note,encoding='utf-8')
    print(primary.to_string(index=False))
    print('\nCorridor attribution:')
    print(comparisons.query("split=='development' and task=='corridor_expansion'").to_string(index=False))


if __name__=='__main__': main()

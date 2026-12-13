from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
from s04_quarter_hour import OUT

def main():
    metrics=pd.concat([pd.read_csv(OUT/'metrics.csv'),pd.read_csv(OUT/'spatial_boosting_metrics.csv')])
    assert len(metrics)==42 and not metrics.duplicated(['model','seed','task']).any()
    summary=metrics.groupby(['model','task'])[['ap','precision','recall','f1','prevalence']].mean().reset_index()
    summary.to_csv(OUT/'comparison.csv',index=False)
    t=np.load(OUT/'evaluation_targets.npz')
    date=pd.DatetimeIndex(t['end_times'])
    geo=np.load(OUT/'graph_and_coordinates.npz')
    np.testing.assert_array_equal(geo['ids'],t['ids'])
    i=date.get_loc('2023-10-04 08:00')
    month=(date-pd.Timedelta(minutes=15)).month
    b=metrics.query("model=='boost_region_graph' and task=='onset'").iloc[0]
    monthly=[]
    models=['boosting','boost_region','boost_region_graph','regional','dynamic']
    for name in models:
        for seed in metrics[metrics.model==name].seed.unique():
            p=np.load(OUT/f'{name}_{seed}_forecast.npz')['prob']
            assert p.shape==t['y'].shape
            for m in sorted(set(month)):
                sl=month==m
                for task,h in [('onset',1),('corridor',1)]:
                    mask=t['mask'][sl,:,h]
                    if task=='corridor': mask=mask & t['near'][sl]
                    monthly.append(dict(model=name,seed=seed,month=m,task=task,
                        ap=average_precision_score(t['y'][sl,:,h][mask],p[sl,:,h][mask])))
    pd.DataFrame(monthly).to_csv(OUT/'monthly_ap_from_saved_forecasts.csv',index=False)
    p=np.load(OUT/'boost_region_graph_42_forecast.npz')['prob'][i,:,1]
    valid=t['mask'][i,:,1];actual=t['y'][i,:,1]&valid; alarm=(p>=b.cutoff)&valid
    fig,ax=plt.subplots(figsize=(7,6),layout='constrained')
    lon,lat=geo['coordinates'].T[::-1]
    ax.scatter(lon,lat,s=12,c='#dbdbdb',label='All retained stations')
    ax.scatter(lon[valid],lat[valid],s=16,c='#788897',label='Evaluable for new onset')
    ax.scatter(lon[actual],lat[actual],s=55,c='#e0981f',marker='o',label='Observed new hotspot')
    ax.scatter(lon[alarm],lat[alarm],s=85,facecolors='none',edgecolors='#00649d',linewidths=1.5,label='Forecast alert')
    ax.set_aspect(1/np.cos(np.deg2rad(lat.mean())))
    ax.set(xlabel='Longitude',ylabel='Latitude',title='San Jose  |  4 Oct 2023, 08:00\nNew high-flow episodes in the next 30 minutes')
    ax.legend(fontsize=8);ax.grid(alpha=.12)
    fig.savefig(OUT/'map_example.png',dpi=160);plt.close(fig)
    table=summary.pivot(index='model',columns='task',values='ap')
    formatted = ['| Model | State AP | Onset AP | Corridor AP |', '|---|---:|---:|---:|']
    for model,row in table.iterrows():
        formatted.append(f'| {model} | {row.state:.4f} | {row.onset:.4f} | {row.corridor:.4f} |')
    note = "# San Jose quarter-hour forecasts\n\n" + "\n".join(formatted)
    (OUT / "results.md").write_text(note + "\n")
    print(table.round(4).to_string())
    print(metrics.query("model.str.startswith('boost') and task=='onset'")[['model','precision','recall','f1']].to_string(index=False))
    print(pd.DataFrame(monthly).query("task=='corridor'").pivot_table(index='model',columns='month',values='ap').round(4))
if __name__=='__main__': main()

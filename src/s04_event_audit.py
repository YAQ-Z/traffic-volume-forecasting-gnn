"""Training/validation-only audit of hour-boundary event definitions.

Smooth quantiles are a sensitivity analysis, not selected prediction targets.
The running direction experiment continues to use its frozen original labels.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from s04_data import ROOT
from s04_core import event_states, ExperimentData


def smooth_calendar_threshold(table, times):
    """Interpolate fixed training quantiles between calendar-hour bin centers.

    Calendar time in the next bin is known; no future observed flow is read.
    Across midnight/weekend boundaries, use the actual neighboring day types.
    """
    left=(times-pd.Timedelta(minutes=30)).floor('h')
    right=left+pd.Timedelta(hours=1)
    lg=((left.day_of_week>=5)*24+left.hour).to_numpy()
    rg=((right.day_of_week>=5)*24+right.hour).to_numpy()
    alpha=np.asarray((times-(left+pd.Timedelta(minutes=30)))/pd.Timedelta(hours=1))
    return (1-alpha[:,None])*table[lg]+alpha[:,None]*table[rg]


def main():
    base=ROOT/'results/s04_direction_v1'
    out=ROOT/'results/s04_event_definition_audit';out.mkdir(exist_ok=True)
    d=ExperimentData(base/'series.npz')
    high_smooth=smooth_calendar_threshold(d.thresholds[2],d.times)
    low_smooth=smooth_calendar_threshold(d.low_thresholds[2],d.times)
    assert np.all(high_smooth>=low_smooth)
    smooth=event_states(d.log>high_smooth,d.log<=low_smooth,d.valid,exit_steps=2)
    definitions=[('node_q90',d.states[0],d.onsets[0],d.thresholds[0][d.groups]),
                 ('calendar_hysteresis',d.states[2],d.onsets[2],d.thresholds[2][d.groups]),
                 ('smooth_calendar_hysteresis',smooth[0],smooth[2],high_smooth)]
    rows,minute_rows=[],[]
    chosen=None
    for split,a,b in [('train','2023-01-01','2023-03-01'),('validation','2023-03-01','2023-04-01')]:
        indices=np.flatnonzero((d.times>=a)&(d.times<b)); indices=indices[(indices>0)&(indices+2<len(d.times))]
        indices=indices[d.times[indices+2]<b]
        for name,state,onsets,threshold in definitions:
            t,n=np.where(onsets[indices]); t=indices[t]
            previous=d.log[t-1,n];current=d.log[t,n]
            mechanical=(threshold[t,n]<threshold[t-1,n])&(previous>threshold[t,n])&(
                previous<=threshold[t-1,n])&(current<=previous)
            rows.append(dict(split=split,definition=name,events=len(t),
                             minute00_fraction=float((d.times[t].minute==0).mean()),
                             threshold_drop_without_flow_increase=int(mechanical.sum()),
                             threshold_drop_fraction=float(mechanical.mean()),
                             state_fraction_on_valid=float(state[indices][d.valid[indices]].mean())))
            for minute in range(0,60,5):
                minute_rows.append(dict(split=split,definition=name,minute=minute,
                                        events=int((d.times[t].minute==minute).sum())))
            if split=='validation' and name=='calendar_hysteresis':
                eligible=np.flatnonzero(mechanical&(t>12)&(t<len(d.times)-14))
                # First chronological example with a fully proxy-valid +/-1h window.
                for pos in eligible:
                    if d.valid[t[pos]-12:t[pos]+14,n[pos]].all():
                        chosen=(int(t[pos]),int(n[pos]));break
    result=pd.DataFrame(rows);result.to_csv(out/'definition_sensitivity.csv',index=False)
    minutes=pd.DataFrame(minute_rows);minutes.to_csv(out/'onset_minute_counts.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
    for name in [x[0] for x in definitions]:
        m=minutes[(minutes.split=='validation')&(minutes.definition==name)]
        axes[0].plot(m.minute,m.events/m.events.sum(),marker='o',label=name)
    axes[0].set(xlabel='Minute within hour',ylabel='Share of event onsets',title='Validation event timing (not prediction scores)')
    axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    if chosen:
        t,n=chosen;ii=np.arange(t-12,t+14)
        f=pd.DataFrame({'Timestamp':d.times[ii],'station':int(d.ids[n]),'flow':d.values[ii,n],
                        'hourly_q90':np.expm1(d.thresholds[2][d.groups[ii],n]),
                        'smooth_q90':np.expm1(high_smooth[ii,n]),
                        'original_onset':d.onsets[2][ii,n],'smoothed_onset':smooth[2][ii,n]})
        f.to_csv(out/'first_validation_boundary_example.csv',index=False)
        axes[1].plot(f.Timestamp,f.flow,label='Recorded flow',c='black')
        axes[1].step(f.Timestamp,f.hourly_q90,label='Hourly q90',where='post',c='#d35f40')
        axes[1].plot(f.Timestamp,f.smooth_q90,label='Interpolated q90',c='#4c78a8')
        axes[1].axvline(d.times[t],ls=':',c='gray')
        axes[1].set(title=f'First qualifying validation example: station {d.ids[n]}',ylabel='Vehicles / 5 min')
        axes[1].legend(fontsize=8);axes[1].tick_params(axis='x',rotation=25)
    fig.savefig(out/'event_definition_audit.png',dpi=180)
    plt.close(fig)
    (out/'README.md').write_text('''# Calendar threshold sensitivity — 2026-11-06

This is a training/validation-only label audit, not a new trained model or a chosen final hotspot definition. Original direction-model experiments keep their frozen labels.

The hourly reference assigns a q90/q75 pair to weekday/weekend × hour using Jan–Feb only. At an hour boundary a threshold can drop abruptly, creating an onset despite non-increasing observed flow. The audit counts a strict subset: the old observation is below/equal the old threshold but above the new threshold, the threshold falls, and flow does not increase. These events still meet the original relative-high-flow definition; they should not automatically be interpreted as increased traffic or physical propagation.

Sensitivity alternative: linearly interpolate the *fixed training quantiles* between calendar hour centers, including the known day type across midnight. The interpolation reads no future observed flow. It preserves q90>=q75 and retains the same three-slot confirmation / two-slot exit logic. Smoothing itself changes the target and does not automatically establish a more correct definition. The previous weekday/weekend background and possible seasonal drift remain limitations.

Counts use all detectable events with confirmation inside each split, not only events reachable from the 15-minute prediction-origin risk set; denominators therefore differ from model evaluation. State fractions here are on proxy-valid individual slots, not the model's future-window eligibility mask.

The illustrated event is the first chronologically qualifying March event with a completely proxy-valid surrounding window. It is a diagnostic of a definition boundary, not a selected model success. Original and smoothed labels may both retain an event at different times; inspect values instead of assuming smoothing eliminates it.
''',encoding='utf-8')
    print(result.to_string(index=False))


if __name__=='__main__': main()

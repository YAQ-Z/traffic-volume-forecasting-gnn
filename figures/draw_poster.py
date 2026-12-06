"""Draw three editable poster figures from verified PeMS predictions and Census geometry."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.markers import MarkerStyle

OUT=Path(__file__).resolve().parent
INK='#182D3A'; MUTED='#485F69'; LIGHT='#DCE5E6'; TEAL='#006C74'; ORANGE='#C45621'
PURPLE='#786398'; LAND='#F6F3EB'; WATER='#DCECF1'
COLORS=['#AABCBF','#E3A13B','#AE3D24']
plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','font.family':'DejaVu Sans',
    'font.size':11,'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':LIGHT,'xtick.color':MUTED,
    'ytick.color':MUTED,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
def put(fig,x,y,s,**kw):
    return fig.text(x,y,s,ha='left',va='top',**kw)
def save(fig,name):
    for ext in ('svg','png'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=320,facecolor='white')
    plt.close(fig)

def baseline(res):
    scores=pd.read_csv(res/'s04_matched_month_v1/all_matched_scores.csv')
    classic=scores[scores.model.isin(['ARIMA(0,1,1)','SARIMA daily','SARIMA weekly','LSTM','Panel ARX','Ridge'])]
    tree=pd.read_csv(res/'s04_long_history_v1/tree_scores.csv')
    weekly=pd.read_csv(res/'s04_weekly_messages_v1/paired_results.csv').query("subset=='all' and model in ['predictive','none']")
    allscores=pd.concat([classic,tree,weekly],ignore_index=True)
    assert allscores.query("split=='test'").n.eq(6673506).all()
    table=allscores.pivot(index='model',columns='split',values='mae').sort_values('test')
    table=table[['2024','2025','test']]
    table.to_csv(OUT/'baseline_mae.csv')
    rename={'predictive':'Traffic GNN','none':'GNN without graph','Ridge':'30-day ridge','HistGB':'Gradient boosting',
            'SARIMA daily':'Daily SARIMA','SARIMA weekly':'Weekly SARIMA','ARIMA(0,1,1)':'ARIMA (0,1,1)'}
    fig=plt.figure(figsize=(12,5.9))
    put(fig,.035,.96,'The GNN lowers 15-minute traffic forecast error',fontsize=23,weight='bold')
    put(fig,.035,.875,'Held-out 2024–2025  •  6,673,506 matched station–intervals  •  Lower MAE is better',color=MUTED,fontsize=13)
    ax=fig.add_axes([.225,.205,.49,.545])
    colors=[TEAL if k=='predictive' else PURPLE if k=='none' else '#83979D' for k in table.index]
    n=len(table); ys=np.arange(n)
    ax.set_ylim(n-.5,-.5);ax.set_xlim(24,51);ax.set_yticks(ys,[rename.get(k,k) for k in table.index]);ax.tick_params(axis='y',length=0,pad=11)
    ax.spines[['left','top','right']].set_visible(False);ax.grid(axis='x',color=LIGHT,lw=.7);ax.set_axisbelow(True)
    ax.set_xticks([25,30,35,40,45,50]);ax.set_xlabel('Mean absolute error  ·  vehicles per station per 15 min',labelpad=9)
    for j,(k,r) in enumerate(table.iterrows()):
        color=colors[j];ax.plot(r.test,j,'o',color=color,ms=10);ax.annotate(f'{r.test:.2f}',(r.test,j),xytext=(10,0),textcoords='offset points',va='center',fontsize=11,weight='bold',color=color if j<2 else MUTED)
        if j==0: ax.get_yticklabels()[j].set_weight('bold');ax.get_yticklabels()[j].set_color(TEAL)
    right=fig.add_axes([.765,.205,.21,.545]);right.set_ylim(ax.get_ylim());right.set_xlim(0,1);right.axis('off')
    for x,year in [(.28,'2024'),(.74,'2025')]:
        right.text(x,-.83,year,ha='center',weight='bold',color=MUTED)
        for j,v in enumerate(table[year]):
            right.text(x,j,f'{v:.2f}',ha='center',va='center',weight='bold' if j==0 else 'normal',color=TEAL if j==0 else MUTED)
    put(fig,.035,.066,'MAE reduction: 9.76% vs. 30-day ridge  •  2.01% vs. the matched network with graph communication disabled.',fontsize=12,weight='bold',color=TEAL)
    save(fig,'01_baseline_comparison')

def geometry():
    parts={}
    for name in ['land','roads','local_roads']:
        with np.load(OUT/'maps'/f'{name}.npz') as g:
            parts[name]=np.split(g['coords'],g['cuts'])
    return parts

def map_axes(ax,geo,extent,roads=True, state=False):
    x0,x1,y0,y1=extent
    def clip(parts):
        return [p for p in parts if p[:,0].max()>=x0 and p[:,0].min()<=x1 and p[:,1].max()>=y0 and p[:,1].min()<=y1]
    ax.set_facecolor(WATER)
    # ESRI shapefile polygons use clockwise exterior rings and counterclockwise holes.
    land=clip(geo['land'])
    def area(p):
        v=p.astype('float64')-p[0];return (v[:-1,0]*v[1:,1]-v[1:,0]*v[:-1,1]).sum()
    land.sort(key=lambda p:-abs(area(p)))
    ax.add_collection(PolyCollection(land,facecolors=[LAND if area(p)<0 else WATER for p in land],edgecolors='#C3CECA',linewidths=.4,zorder=0))
    if roads and not state:
        ax.add_collection(LineCollection(clip(geo['local_roads']),colors='#D7D6CC',linewidths=.48,zorder=.7))
    if roads:
        ax.add_collection(LineCollection(clip(geo['roads']),colors='#ADB6B3' if not state else '#D8DBD4',linewidths=.95 if not state else .36,zorder=1))
    ax.set_xlim(x0,x1);ax.set_ylim(y0,y1);ax.set_aspect(1/np.cos(np.deg2rad((y0+y1)/2)))
    ax.set_xticks([]);ax.set_yticks([])
    for sp in ax.spines.values():sp.set_visible(False)

def label(ax,x,y,text,**kw):
    ax.annotate(text,(x,y),fontsize=9,color=MUTED,**kw)

def corridor(d,info,geo,res):
    a,b=int(d['a']),int(d['b']);lon,lat=d['lon'],d['lat']
    y=d['truth'];cut=d['threshold']
    # Label every point by when the 15-minute interval ends, including the forecasts.
    ends=pd.DatetimeIndex(d['times'])+pd.Timedelta(minutes=15)
    fig=plt.figure(figsize=(13,6.4))
    put(fig,.035,.965,'A neighbor’s surge preceded a second hotspot on US 101',fontsize=22,weight='bold')
    put(fig,.035,.883,'Rohnert Park, California   /   Northbound US 101   /   Monday, March 11, 2024',fontsize=13,color=MUTED)
    ax=fig.add_axes([.036,.185,.32,.61])
    cx,cy=(lon[a]+lon[b])/2,(lat[a]+lat[b])/2
    ex=(cx-.038,cx+.038,cy-.044,cy+.044);map_axes(ax,geo,ex)
    close=(abs(lon-cx)<.038)&(abs(lat-cy)<.044)
    ax.scatter(lon[close],lat[close],s=22,c='#7F9597',edgecolors='white',lw=.5,zorder=2)
    for n,tag,offset,c in [(a,'A  ·  16:00',(-9,-16),ORANGE),(b,'B  ·  16:30',(9,7),TEAL)]:
        ax.scatter(lon[n],lat[n],s=140,c=c,edgecolors='white',lw=2,zorder=4)
        ax.annotate(tag,(lon[n],lat[n]),xytext=offset,textcoords='offset points',ha='right' if n==a else 'left',weight='bold',fontsize=11,color=c,zorder=5,bbox=dict(fc='white',ec='none',alpha=.88,pad=1))
    ax.text(.74,.22,'US 101',transform=ax.transAxes,ha='center',fontsize=9,color=MUTED,weight='bold',bbox=dict(fc=LAND,ec='none',pad=1))
    ax.text(.035,.96,'Observed hotspot onset',transform=ax.transAxes,va='top',color=INK,fontsize=11,weight='bold')
    x0=ex[0]+.005;y0=ex[2]+.005;ax.plot([x0,x0+1/(111.2*np.cos(np.deg2rad(cy)))],[y0,y0],c=INK,lw=2);ax.text(x0,y0+.0014,'1 km',fontsize=8)
    ax.text(.96,.05,'N ↑',transform=ax.transAxes,ha='right',weight='bold')
    ax2=fig.add_axes([.442,.31,.53,.405])
    series=[('truth','Observed at B',INK,'-',3.3,'o'),('predictive','Traffic GNN',TEAL,'-',2.6,'D'),('none','GNN without graph',PURPLE,'--',2.0,'s'),('Ridge','30-day ridge','#B77D27',':',2.2,'^')]
    for key,name,c,ls,lw,m in series:
        ax2.plot(ends,d[key][:,b],ls,marker=m,label=name,color=c,lw=lw,ms=4.5,zorder=4 if key in ('truth','predictive') else 3)
    ax2.step(ends,cut[:,b],where='post',color='#818A8F',lw=1.4,ls='-.',label='Hotspot threshold')
    ax2.axvspan(ends[2],ends[3],color='#DDEEE9',alpha=.75,zorder=0)
    ax2.grid(axis='y',color=LIGHT,lw=.8);ax2.set_axisbelow(True);ax2.set_ylabel('Vehicles / 15 min',fontsize=11)
    ax2.xaxis.set_major_locator(mdates.MinuteLocator(byminute=[0,15,30,45]));ax2.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax2.set_xlabel('Interval end · local time',fontsize=11)
    ax2.legend(loc='lower left',bbox_to_anchor=(-.02,1.01),ncol=3,fontsize=9,frameon=False,columnspacing=1.3,handlelength=2)
    put(fig,.44,.225,'At 16:15 the GNN forecast 1,046 vehicles at B for 16:15–16:30.\nThe threshold was 1,032. Both controls first crossed it one forecast later.',fontsize=11,color=TEAL,weight='bold',linespacing=1.4)
    ap=pd.read_csv(res/'s04_weekly_messages_v1/neighbor_onset.csv').query("split=='test'").groupby('model').agg({'AP':'mean','n':'first','onsets':'first'})
    put(fig,.035,.137,f"Across {int(ap.loc['predictive','n']):,} at-risk station–intervals, onset average precision was {ap.loc['predictive','AP']:.3f} with graph messages and {ap.loc['none','AP']:.3f} without.",fontsize=11,weight='bold')
    metrics=pd.read_csv(OUT/'onset_alerts.csv').groupby('model')[['onset_recall','false_positive_rate']].mean()
    rates=lambda k: (100*metrics.loc[k,'onset_recall'],100*metrics.loc[k,'false_positive_rate'])
    put(fig,.035,.104,'Onset recall / false-positive rate: GNN %.1f%% / %.1f%%    ·    No graph %.1f%% / %.1f%%    ·    LSTM %.1f%% / %.1f%%.'%(*rates('predictive'),*rates('none'),*rates('LSTM')),fontsize=10.5)
    put(fig,.035,.067,'Illustrative case selected for an earlier GNN alert. Predictions update every 15 min. Sequential threshold crossings do not establish causation.\nMap: U.S. Census Bureau, 2024 TIGER/Line roads and cartographic county boundaries. Sensors: PeMS District 4.',fontsize=9,color=MUTED,linespacing=1.4)
    save(fig,'02_corridor_onset')

def footprint(d,info,geo):
    fig=plt.figure(figsize=(15.8,9.1))
    put(fig,.025,.972,'Where did high flow appear in the next hour?',fontsize=25,weight='bold')
    put(fig,.025,.912,'One GNN forecast issued at 16:15 on March 11, 2024  •  Four successive 15-minute intervals  •  No observations added after issue',fontsize=13,color=MUTED)
    x,y=d['lon'],d['lat'];cut=d['threshold'][3:];obs=d['truth'][3:];pred=d['fixed']
    usable=d['active']&np.isfinite(obs).all(0)&(np.isfinite(cut)&(cut>0)).all(0)
    bay=(min(x)-.06,max(x)+.06,min(y)-.07,max(y)+.07)
    locator=fig.add_axes([.022,.47,.18,.37]);map_axes(locator,geo,(-124.7,-113.9,32.2,42.3),roads=False)
    locator.set_facecolor('#EDF1F0')
    locator.add_patch(Rectangle((bay[0],bay[2]),bay[1]-bay[0],bay[3]-bay[2],fc='none',ec=TEAL,lw=1.6))
    locator.scatter(x,y,s=.7,c=TEAL,lw=0)
    locator.text(.61,.60,'California',transform=locator.transAxes,ha='center',color=MUTED,fontsize=11,weight='bold')
    put(fig,.03,.454,'Reading a station',fontsize=15,weight='bold')
    key=fig.add_axes([.029,.357,.16,.09]);key.axis('off');key.set_xlim(0,1);key.set_ylim(0,1)
    def halves(ax,xx,yy,c1,c2,size):
        for side,color in [('left',c1),('right',c2)]:
            ax.scatter(xx,yy,s=size,marker=MarkerStyle('o',fillstyle=side),c=color,linewidths=0,zorder=5)
    halves(key,[.46],[.53],[COLORS[2]],[COLORS[1]],520)
    key.text(.33,.52,'actual',ha='right',va='center');key.text(.59,.52,'forecast',va='center')
    put(fig,.03,.342,'Flow ÷ local threshold',fontsize=12,weight='bold')
    for j,(c,txt) in enumerate(zip(COLORS,['≤ 1.00   usual range','1.00–1.10   elevated','> 1.10   high'])):
        put(fig,.031,.301-j*.037,'●',color=c,fontsize=14)
        put(fig,.050,.298-j*.037,txt,fontsize=10.5)
    put(fig,.03,.168,f'{usable.sum():,} of {len(x):,} stations\nvalid at all four horizons.\nPale crosses mark the rest.',fontsize=10.5,color=MUTED,linespacing=1.5)
    # Two rows of two geographic panels with shared extent and non-overlapping time labels.
    rows=[]
    for j,(xx,yy) in enumerate([(.24,.475),(.62,.475),(.24,.089),(.62,.089)]):
        rect=[xx,yy,.354,.31]
        ax=fig.add_axes(rect);map_axes(ax,geo,bay,state=True)
        oy,py=obs[j]/cut[j],pred[j]/cut[j];co=np.digitize(oy,[1,1.1],right=True);cp=np.digitize(py,[1,1.1],right=True)
        calm=usable&(co==0)&(cp==0); hot=usable&~calm
        ax.scatter(x[~usable],y[~usable],s=6,marker='x',color='#B1BDBF',lw=.6,zorder=2)
        ax.scatter(x[calm],y[calm],s=6,c=COLORS[0],lw=0,zorder=3)
        halves(ax,x[hot],y[hot],np.array(COLORS)[co[hot]],np.array(COLORS)[cp[hot]],21)
        for cx,cy,title,offset in [(-122.4194,37.7749,'SF',(-6,-1)),(-121.8863,37.3382,'San Jose',(3,-8))]:
            ax.annotate(title,(cx,cy),xytext=offset,textcoords='offset points',ha='right' if title=='SF' else 'left',fontsize=7,color=INK,zorder=6,bbox=dict(fc='white',ec='none',alpha=.84,pad=.4))
        both=int(np.sum(usable&(co>0)&(cp>0)));miss=int(np.sum(usable&(co>0)&(cp==0)));false=int(np.sum(usable&(co==0)&(cp>0)))
        t0=pd.Timestamp(d['times'][3+j]);t1=t0+pd.Timedelta(minutes=15)
        # Make annotation columns directly adjacent to geography rather than overplotting stations.
        left=ax.get_position().x1+.009
        put(fig,left,yy+.26,f'+{(j+1)*15} min',fontsize=16,color=TEAL,weight='bold')
        put(fig,left,yy+.222,f'{t0:%H:%M}–{t1:%H:%M}',fontsize=11)
        put(fig,left,yy+.153,f'{both}   matched\n{miss}   missed\n{false}   false alerts',fontsize=10.5,linespacing=1.55,color=MUTED)
        rows.append(dict(horizon_minutes=(j+1)*15,valid=int(usable.sum()),observed=int(both+miss),forecast=int(both+false),hits=both,misses=miss,false_alarms=false))
    put(fig,.025,.052,'Hotspot threshold = station-specific 90th percentile for the same weekday and hour in training (2021–June 2023). No station estimates outside District 4.',fontsize=10,color=MUTED)
    put(fig,.025,.026,'Geography: U.S. Census Bureau 2024 cartographic boundaries and TIGER/Line roads. Station locations: PeMS. Counts describe this forecast issue only.',fontsize=9,color=MUTED)
    pd.DataFrame(rows).to_csv(OUT/'forecast_horizons.csv',index=False)
    save(fig,'03_one_hour_hotspot_map')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('project',type=Path);args=p.parse_args()
    res=args.project/'results';d=np.load(OUT/'case_data.npz');info=json.loads((OUT/'case.json').read_text());geo=geometry()
    baseline(res);corridor(d,info,geo,res);footprint(d,info,geo)

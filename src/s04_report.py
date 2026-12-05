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
    lines=['# S04 热点与固定/动态图：第一轮实验报告','',
           '本报告及配套代码由 AI 生成，供课程项目探索与两位组员共同设计使用；不是团队原创代码或最终提交。',
           '',f'结果目录：{folder}。神经模型统一预算 {budget} epochs。'+(f'传统基线复用 {baseline_folder}，已核验相同数据、代码和训练时刻；没有重新拟合或混合不同神经训练预算。' if baseline_folder else ''),
           '', '## 实验范围', '',
           f'2023 年圣何塞附近 {audit["selected_nodes"]} 个站点，最远距预设中心 {audit["max_anchor_km"]:.2f} km。保持 5 分钟分辨率，每 15 分钟发起一次预测，预测未来 30 分钟。1–2 月训练、3 月验证、4 月开发评估；未进行 C 冷启动或 D 时间尺度比较。',
           '', '年度 CSV 是作者整理数据，不是真正带观测质量字段的原始记录。主规则排除非正值、非有限值和已经连续相同达 12 格的记录。它是保守代理，会排除真实零，也无法识别全部上游填补。4 月覆盖下降不能简单解释成模型退化。',
           '', markdown(pd.DataFrame(audit['split_quality']).T.reset_index().rename(columns={'index':'split'})),
           '', f'128 个节点只有 {supplemental["unique_coordinate_pairs"]} 个不同坐标位置，{supplemental["nodes_sharing_coordinates"]} 个节点与其他节点共享坐标。因此距离为零不等于同一节点或同一行驶方向。非有限值集中在 {supplemental["first_nonfinite_time"]} 至 {supplemental["last_nonfinite_time"]}，共 {supplemental["nonfinite_slots"]} 个时间格；时间保持来源的无时区格式，不将这些缺口填成流量零。',
           '', '## 三种热点定义', '',
           '- node_q90：本站训练期 90% 分位数，持续 3 格进入，低于阈值退出。',
           '- calendar_q90：本站工作日/周末 × 小时的训练期 90% 分位数，持续 3 格进入。',
           '- calendar_hysteresis：同上进入，连续 2 格低于同组 75% 分位数退出。',
           '', '开始时刻事后定位到连续高值的第一格，实时状态要等到第三格才能确认。未来 30 分钟开始标签需要额外 10 分钟确认，因此按 t+40 分钟切断样本，不让确认跨越时间划分。当前已经高但尚未确认的站点不进入出现风险集。',
           '', '扩展任务：在当前已确认热点 2 km 内，当前未热的站点未来是否出现热点。邻域独立于模型图，包含不扩展的负样本。这是局部热点先后变化，不能证明车辆或拥堵的因果传播。',
           '', markdown(labels[labels.task=='onset'][['split','definition','eligible','positive','prevalence']]),
           '', markdown(episodes),
           '', f'![热点定义对比]({folder}/label_comparison.png)',
           '', f'![固定验证日的热点分布]({folder}/hotspot_definition_snapshots.png)',
           '', '阈值从训练冻结，月份变化可使类别比例漂移。不同标签 AP 不可当作同一任务直接比较优劣。零值保留敏感性只审计标签占比，没有重训模型；见 zero_policy_sensitivity.csv。',
           '', '## 模型与构图', '',
           '所有神经模型共享历史窗口 MLP 编码器（最近 2 小时残差/有效性、日/周历史、当前状态和阈值差、日历、坐标、训练统计量）、自节点/邻居投影和 6 个输出头。它是轻量原型，不是 TCN/GRU 或已发表模型复现。self 对照以自己作为唯一消息源，保持投影参数数量。',
           '', '固定图：地理、去周期残差相关、两者几何融合、有向时滞融合；每点 8 个入邻居。时滞从训练期 5/15/30 分钟中选择，并传入对应过去源站点的编码。随机图为同入度负对照。',
           '', '动态图：rolling 用截至当前的 2 小时相关性重选边；attention 用当前历史编码的 query/key 选择边。二者从 24 个地理候选中保留 8 个邻居，先验为距离指数权重。adaptive_static 用学习的固定节点嵌入作静态权重对照。动态图更大的候选集、额外参数和优化难度需要纳入解释。',
           '', '传统模型使用相同局部信息；histgb_geo 另加地理邻居汇总。每个分类头最多 60,000 条训练节点-时刻样本，神经模型使用同一 seed 的最多 2,400 个训练时刻及全部节点，二者数据预算不同。神经模型 2 seeds，传统模型 1 seed，均按验证集选择概率阈值；神经模型按验证 BCE 选择 epoch。',
           '', markdown(pd.read_csv(folder/'graph_audit.csv')),
           '', f'![三种固定图]({folder}/graph_comparison.png)',
           '', '## 开发评估结果（AP）', '',f'![热点出现预测 AP]({folder}/onset_ap.png)','']
    for task in ['onset','expansion','state']:
        table=summary[summary.task==task].pivot(index='model',columns='definition',values='mean').reindex(index=ORDER,columns=DEFINITIONS)
        lines.extend([f'### {task}', '',markdown(table.reset_index()),''])
    lines.extend(['## 逐日配对差异与训练记录', '',
        'paired_day_ap_differences.csv 给出相对 self 的每日 AP 差值，对 4 月的日期进行配对 bootstrap。区间针对“平均每日 AP 差值”，不是全月 pooled AP；按日重采样仍不能消除跨日依赖。各 seed 单独报告，不把相关节点当独立样本。探索性多重比较，不能直接宣称显著领先。',
        '', markdown(uncertainty[uncertainty.definition=='calendar_hysteresis']),
        '', markdown(meta), '',
        f'如果最佳 epoch 落在 {budget} 的预算边界，表示可能尚未收敛；动态/静态结论仅限此训练预算。event_precision/event_recall、每个可评估节点日误报数、匹配事件提前量在 all_metrics.csv 中；提前量只对匹配事件报告，必须连同召回率看。',
        '', '## 证据边界与下一步', '',
        '- 地理图不等于道路连接：缺少道路方向/连接，坐标相同或邻近可能对应不同方向。边只代表候选关系。',
        '- 这里没有在原始观测上恢复全年 missing mask，不能作为正式无泄漏评估；缓存中的源文件上游填补风险仍在。',
        '- 单片区域、单年度前四个月，覆盖变化和训练阈值漂移限制外推。4 月已经作为开发数据查看，不再是未触碰测试集。',
        '- 当前扩展以站点集合定义，不代表连续地理面积；区域边界外的邻居缺失。',
        '- 根据结果收窄标签定义/边设计，再扩大地理区域或跨年验证；C 和 D 仍待之后执行。',
        '', '## 复现', '', '从 SC670/project 运行：', '', '```bash',
        'OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m unittest discover -s tests -v',
        f'OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python src/s04_run.py --tag {args.tag} --epochs {budget}'+(' --skip-baselines' if baseline_folder else ''),
        f'OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python src/s04_report.py --tag {args.tag}'+(f' --baseline-tag {args.baseline_tag}' if baseline_folder else ''),
        '```','', '已完成模型会跳过。代码或协议变化时须使用新 tag；不要覆盖旧证据。源 CSV/坐标未修改。', '',
        '参考设计依据：[DCRNN](https://research.google/pubs/diffusion-convolutional-recurrent-neural-network-data-driven-traffic-forecasting/)、[Graph WaveNet](https://ijcai.org/Proceedings/2019/264)、[DGCRN](https://arxiv.org/abs/2104.14917)。这些工作说明有向/自适应图已有成熟研究，本轮不宣称方法首创。'])
    report=ROOT/'reports'/f'{args.tag}_results.md';report.write_text('\n'.join(lines))
    print(report)
    print(summary[summary.task=='onset'].pivot(index='model',columns='definition',values='mean').reindex(ORDER).to_string())


if __name__=='__main__': main()

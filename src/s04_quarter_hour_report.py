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
    formatted=['| 模型 | 状态 AP | 出现 AP | 走廊扩展 AP |','|---|---:|---:|---:|']
    for model,row in table.iterrows():
        formatted.append(f'| {model} | {row.state:.4f} | {row.onset:.4f} | {row.corridor:.4f} |')
    note='''# 圣何塞 8 公里范围内的十五分钟流量预测

使用 2022-12-13 元数据中的公路、方向和坐标，按中心 (37.36, −121.90) 选取 389 个站点。2023 上半年完整十五分钟格覆盖率达到 90% 的 198 站进入对照，其中主路 183、入口 8、出口 3、连接道 4。作者年度文件缺少原始观测标志，使用有限正流量和只利用过去记录的连续常值过滤。三条记录全部有效才对齐自然刻钟求和。时间戳以区间右端表示信息可用时刻。

一格总量高于本站平滑日历 q90 即进入，降至 q75 或更低即退出。工作日/周末各小时分位数在 1–6 月拟合，按各格中心时刻插值。该规则衡量高十五分钟总量，允许格内出现尖峰；与五分钟实验连续三格超阈值的事件含义不同。缺失后须先见低值才重新确认状态。状态预测对应预测时刻后30分钟结束的时间格。出现预测针对当前已知未热站点，目标为未来两个时间格之一开始新的高流量事件。走廊扩展还要求当前两公里内另一个同路同向站点已热。

1–6月训练、7–8月验证、9–12月评估。保留七天历史，监督窗口完整处于各自时间段。各方法使用相同的2400个训练时刻，神经模型联合学习两个任务，用种子42和43分别训练15轮，以每隔6个验证时刻计算的平均损失选择轮次；阈值在完整验证集选定。树模型每个任务使用相同抽样规则选取至多10万个合格站点时刻，迭代100次。两类模型的样本与优化预算不同。鉴于先看到了第一轮结果，额外的两种空间梯度提升属于探索性比较。未在独立地区或年份重复。

固定图按地理距离和训练期去日历背景后的相关性选8个邻居；动态图在相同8个邻居内根据当前历史表示学习权重。两者都含区域平均分支，随机对照打乱每站的邻居并保留权重。梯度提升的空间对照依次加入其他站点的平均残差、阈值距离、已热比例，再加入固定图邻居相应的加权摘要。走廊评价集合独立于模型图。

'''+ '\n'.join(formatted)+'''

comparison.csv 包含完整精确率、召回率和 F1。各模型的预测文件与 evaluation_targets.npz 和 graph_and_coordinates.npz 按同一时间、同一站点顺序排列。概率以 float16 存储，月度 AP 从压缩概率复算，主表在压缩前计算。地图示例使用固定的10月4日早8点，蓝圈为验证阈值发出的预警，橙点为随后观测到的事件，坐标重合的站点可能遮挡。仅在可评估的未热站点上展示预警。
'''
    (OUT/'results_zh.md').write_text(note,encoding='utf-8')
    print(table.round(4).to_string())
    print(metrics.query("model.str.startswith('boost') and task=='onset'")[['model','precision','recall','f1']].to_string(index=False))
    print(pd.DataFrame(monthly).query("task=='corridor'").pivot_table(index='model',columns='month',values='ap').round(4))
if __name__=='__main__': main()

"""Summarize direction ablations with paired week contrasts and matched-node sensitivity."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from s04_signed_corridors import OUT,BASE

metrics=pd.read_csv(OUT/'metrics.csv'); weeks=pd.read_csv(OUT/'weeks.csv')
assert len(metrics)==36 and not metrics.duplicated(['model','graph','seed','task']).any()
e=pd.read_csv(OUT/'directed_edges.csv')
t=np.load(OUT/'evaluation_samples.npz')
m=pd.read_csv(BASE/'stations.csv').query('core').set_index('ID')
assert set(t['station']).issubset(set(m.index))
assert set(np.load(OUT/'train_samples.npz')['station'])==set(m.index)
a=m.loc[e.source].reset_index();b=m.loc[e.target].reset_index()
extract=lambda s:s.str.extract(r'^([A-Za-z]*)([0-9.]+)([A-Za-z]*)$')
p,q=extract(a.State_PM),extract(b.State_PM);delta=pd.to_numeric(q[1])-pd.to_numeric(p[1])
comparable=(a.County==b.County)&(p[0]==q[0])&(p[2]==q[2])&delta.notna()&delta.ne(0)
assert ((np.sign(delta)==np.sign(b.Abs_PM-a.Abs_PM))|~comparable).all()
print('Independent field ordering check',int(comparable.sum()))
both=np.isin(t['station'],list(set(e.source)&set(e.target)))
rows=[]
for r in metrics.query("task=='corridor'").itertuples():
    prob=np.load(OUT/f'{r.model}_{r.graph}_{r.seed}.npy')
    idx=t['corridor']&both
    rows.append(dict(model=r.model,graph=r.graph,seed=r.seed,task='both_sides_corridor',n=int(idx.sum()),
                     ap=average_precision_score(t['onset'][idx],prob[idx])))
summary=pd.concat([metrics,pd.DataFrame(rows)]).pivot_table(index=['model','graph'],columns='task',values='ap').reset_index()
summary.to_csv(OUT/'summary.csv',index=False)
diff=[]
for (model,task),g in weeks.groupby(['model','task']):
    pivot=g.pivot_table(index='week',columns='graph',values='ap')
    for strategy,ref in [('forward','symmetric'),('reverse','symmetric'),('forward','reverse'),
                         ('two_way','symmetric'),('two_way','random_two_way')]:
        d=(pivot[strategy]-pivot[ref]).to_numpy()
        rng=np.random.default_rng(2023)
        samples=rng.choice(d,(5000,len(d))).mean(1)
        diff.append(dict(model=model,task=task,graph=strategy,ref=ref,weeks=len(d),week_mean=d.mean(),
                         lo=np.quantile(samples,.025),hi=np.quantile(samples,.975)))
diff=pd.DataFrame(diff);diff.to_csv(OUT/'paired_weeks.csv',index=False)
print(summary.round(4).to_string(index=False))
print(diff.query("task=='corridor'").round(4).to_string(index=False))
labels={'local':'仅本站','symmetric':'无向','forward':'顺行','reverse':'逆行','two_way':'上下游分开','random_two_way':'随机分配方向后分开'}
table=['| 邻居信息 | 树模型出现 AP | 树模型扩展 AP | 图网络出现 AP | 图网络扩展 AP |','|---|---:|---:|---:|']
for kind,name in labels.items():
    sel=summary[summary.graph==kind].set_index('model')
    table.append(f"| {name} | {sel.loc['boost','onset']:.4f} | {sel.loc['boost','corridor']:.4f} | {sel.loc['graphnet','onset']:.4f} | {sel.loc['graphnet','corridor']:.4f} |")
note='''# S04 核心站点车流方向对照实验

固定上一轮地图的 1,256 个站点，预测当前未热站点未来 30 分钟内出现高流量事件。方向来自实验开始前的 PeMS 元数据 Dir。用同一公路、同一方向的 Abs_PM 判断里程次序。Caltrans 记载的反向编号公路中本数据包含 I-580 和 I-780，其里程向西增加。现场交通方向标记表示公路标示方向。一对站点在走廊中的次序属于推断，现有数据不能逐车跟踪，也不能核实两站间所有匝道、出口或跨高速的转向。

原有 1,899 对候选站点依照相同里程、设施连接不确定等规则排除 383 对，保留 1,516 个走廊关联。主路至主路 1,324 条，入口至下游主路 120 条，主路至下游出口 72 条。可在同县、相同里程前后缀下比较的 1,252 条边，Abs_PM 和 State_PM 排序一致。有边的站点 1,184 个，余下 72 个靠自身时间信息预测。可同时接收上游、下游信息的站点 899 个。

固定相同站点对、距离权重和评价样本，比较本站、双向合并、顺车流传信、逆车流传信、上下游分开以及随机定向后分开。顺行表示用上游站帮助下游站预测。两路消息使用相同字段，单路在网络两通道复制，无图填零；同一网络参数预算。邻居消息包含当前及前一刻的流量残差、距阈值的差和已热状态，忽略缺失来源，按有效权重归一。图网络为单层固定聚合图卷积接 MLP；树模型为梯度提升。随机方向对照使用一个固定的方向置换。所有模型相同的训练站点时刻、相同的本站时间特征，神经网络两个种子，树模型一个种子。

2023 年十五分钟总量，1–6 月拟合平滑日历阈值并训练，7–8 月验证，9–12 月比较。按各时段从有效且当前未热的站点时刻随机抽取 20 万、10 万、40 万条。训练样本覆盖全部 1,256 站，评估样本实际覆盖 1,249 站。指标针对抽样记录。出现目标与上轮相同。走廊扩展在同路同方向 2 公里内有已热邻站的风险子集中评估，全体模型共享该子集；指标描述空间上的先后出现。后四个月也用于过往探索，本次为开发比较。代理有效性不能排除上游插补。训练及评估数据来自同一地区和年份。

'''+ '\n'.join(table)+'''

summary.csv 还包含限制在同时有上游与下游的站点后的走廊 AP。paired_weeks.csv 是逐周配对 AP 差与按周重采样的探索性 95% 区间，先在同周平均神经网络两种子的 AP，再比较方向。周均差与汇总 AP 差口径不同。metrics.csv 包含按验证集选择阈值后的报警指标。directed_edges.csv 含源和目标 ID、方向、设施类型、里程和距离。edge_audit.csv 保留全部候选对及取舍依据。

官方里程说明：https://postmile.dot.ca.gov/PMQT/documents/CALTRANS%20POSTMILE%20SYSTEM%20061016.pdf 。
'''
(OUT/'direction_results_zh.md').write_text(note)

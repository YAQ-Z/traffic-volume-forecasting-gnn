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
    primary.columns=[{'state':'状态 AP','onset':'出现 AP','local_expansion':'地理扩展 AP','corridor_expansion':'同向走廊扩展 AP'}[c] for c in primary.columns]
    primary=primary.reset_index()
    valid=summary.query("split == 'validation'").pivot(index='model',columns='task',values='ap_mean').loc[order].reset_index()
    alarm=allm.query("split=='development' and definition=='calendar_hysteresis' and task=='onset'").groupby('model')[['event_precision','event_recall','event_f1','median_lead_minutes']].mean().loc[order].reset_index()
    epochs=[]
    for p in sorted(out.glob('*/completed.json')):
        d=json.loads(p.read_text())
        if d['kind']=='neural':
            epochs.append({k:d[k] for k in ['model','seed','best_epoch','parameters','edge_weight_std','mean_degree']})
    pd.DataFrame(epochs).to_csv(out/'training_selection.csv',index=False)
    note='''# S04 方向约束图实验：完整结果（2026-11-06）

本轮已经完成数据坐标核查、10种神经结构×2个随机种子、3种传统模型、16项完整性检查。AI生成的探索材料，保留旧结果。原始下载文件没有改动。

## 研究问题与实验范围

研究对象是高流量热点事件的未来状态、产生和空间共同演化，不是仅凭流量判定拥堵。主要定义为同时段训练期q90进入、连续三格确认、q75滞回退出；另外两个定义的完整结果也保留。固定图/动态图改善是待检验假设，不预设一定成立。

修正后123个站点，原生5分钟数据，每15分钟预测未来30分钟。1–2月训练，3月选checkpoint和阈值，4月为已多次查看的开发集。两个seed不足以作大范围结论。不要把本表与旧128站点实验直接相减来声称提升。

## 坐标与边的核查

原128个节点中26个导出坐标与2022-12-13快照不一致。五个偏差较大站点被5km研究半径规则排除；不按预测结果选择或补充节点。其余123节点只更新坐标，保留原始流量、质量掩码和时间标签，测试确认保持一致。站点元数据日期早于训练期；快照不等于逐日核验。

排除站点：

{excluded}

图审计：

{graphs}

同公路同方向是候选关联约束，不是已恢复的真实道路拓扑。主路、入口、出口仍为不同节点；当前图未区分消息的关系类型，也未核实所有上下游或互通立交连接。

## 主候选定义：开发集全部结果

下表是两seed均值；传统模型一个seed。AP是平均精确率，不是准确率。不同任务正例比例不同，不能因扩展AP较高就认定扩展更容易或图更有效。

{primary}

主定义标签数量与正例比例：

{labels}

验证集对应结果：

{validation}

## 实际事件报警表现

窗口阈值来自验证集F1。一对一事件匹配，30分钟报警冷却；提前量只对成功匹配的事件计算，必须连同precision/recall阅读。

{alarms}

## 归因比较

下面是开发集逐日AP差异，先在同一天平均两个seed的差值，再按天重采样2000次。区间不等于总体pooled AP差值的区间，未充分覆盖跨日相关性，也未进行多重比较校正；只作探索性证据。

{comparisons}

所有模型相对无图的比较另见 `paired_daily_comparisons.csv`。静态可学习图使用节点嵌入，参数量不同；动态注意力使用历史编码，具体数量见 `training_selection.csv`。

## 后续实现路线

1. **先确认空间信息提供独立增益。** 对比区域平均、匹配度数随机图、梯度提升+同向邻居摘要。仅超过无图不足以证明捕捉了物理传播。如果严格同向图不占优，应研究区域背景和道路局部信息的组合，而非仅增强硬约束。
2. **把不同关系的消息分开。** 以道路编号、方向、类型和里程信息建立主路—主路、入口—主路、主路—出口候选关系；上下游必须核验里程方向，不能仅用纬度判断。加入独立区域背景分支，时滞和关系门控仅使用预测时刻已知信息。用同骨干无图、多关系随机图以及静态/动态门控做消融。
3. **保留时间编码与事件输出的分工。** 以共享TCN/GRU编码各站历史，再聚合关系消息，输出热点出现概率、未来状态及后续事件持续/消退；先比较同时间骨干的无图与GNN。现有实验仍是历史窗口MLP，不是上述完整模型已实现。
4. **验证标签的稳定性。** 当前主定义状态正例率从训练约5.5%升至开发约14.9%，固定两个月日历阈值可能受季节/站点变化影响。以后预先固定更长训练背景或仅用历史的滚动背景，记录规则改变造成的标签差异；不能选择使模型得分更高的阈值作为唯一理由。
5. **A+B形成证据后再做C。** 新区域节点须从训练图、归一化、相关性估计和阈值拟合中全部留出。按短支持历史（例如6小时/1天/7天）接入，用元数据与共享函数构边；不能预先利用新节点整月分位数。动态图和新节点归纳能力是两回事，分别评价。D多时间跨度仍最后开展。
6. **冻结方案后外部验证。** 留后续未用月份/其他区域作为一次性测试；报告误报、漏报、提前量和成功/失败事件示例。当前不将4月包装成最终未见测试集。

## 与已有工作的关系

- [DCRNN](https://arxiv.org/abs/1707.01926)：结合有向空间关联与时间模型，支持“道路方向有意义”的设计依据，但不保证本任务会获益。
- [Graph WaveNet](https://ijcai.org/Proceedings/2019/264)：用节点嵌入学习邻接，不能直接等同于随输入变化的动态图。
- [DGCRN](https://arxiv.org/abs/2104.14917)：将输入相关的动态图与预定义图结合；本轮小模型不是该论文复现。
- [GraphSAGE](https://proceedings.neurips.cc/paper_files/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html)：共享邻域聚合函数可以处理未见节点；冷启动需独立评测。
- [EvoXXLTraffic](https://arxiv.org/abs/2605.29768)：作者本身已研究传感器演化和年度流式预测。因此“动态图+新站点”本身不能直接宣称新颖；本项目可聚焦有方向的热点事件演化及其冷启动稳定性。

## 文件与复现

- `src/s04_direction_run.py`：数据校正、图、训练、保存预测。
- `src/s04_direction_report.py`：完整表格、图、配对差异。
- `reports/s04_direction_protocol.md`：查看本轮开发分数前固定的方案。
- `results/s04_direction_v1/`：全部模型、预测、标签、元数据审计、代码快照与哈希。
- `tests/test_s04_direction.py`：方向边约束、孤立节点attention、原始值/标签保持、随机图公平性和因果输入等检查。

运行：`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python src/s04_direction_run.py`；重建报告：`.venv/bin/python src/s04_direction_report.py`。配置/代码变化使用新tag，避免覆盖既有结果。

质量限制：下载的是作者处理后的年度流量矩阵，无原始Percent Observed字段。正值和因果常量过滤只是代理，可能包含上游插补；不能把所有数值都视作真实现场观测。
'''
    note=note.format(excluded=table(audits.loc[~audits.retained,['ID','Fwy','Dir','Type','coordinate_shift_km','anchor_km']]),
                     graphs=table(graph),primary=table(primary),validation=table(valid),alarms=table(alarm),
                     labels=table(labelaudit.query("definition=='calendar_hysteresis'").drop(columns='definition')),
                     comparisons=table(comparisons.query("split=='development' and task=='corridor_expansion'").drop(columns=['split','task'])))
    overview = """## 本轮结论

严格的同路同向约束尚未产生稳定优势。主定义上，无图的出现/同向扩展AP为0.3516/0.4232；区域平均为0.3587/0.4245；动态地理注意力为0.3564/0.4308；动态同向注意力为0.3500/0.4174。动态地理注意力相对无图的同向扩展逐日AP差值为0.00214，探索性95%区间[-0.00472,0.00899]，跨零。不能将表中微小均值差描述为已经证实的传播优势。

成功匹配事件的提前量中位数为20分钟，但动态地理注意力的事件precision约0.345、recall约0.449，因此目前还不是高可靠报警系统。

最值得推进的是：先稳定热点事件语义，再让模型分别学习区域共同背景与道路局部关系；不能把同向硬约束本身当成已验证的创新贡献。

"""
    note=note.replace('## 研究问题与实验范围',overview+'## 研究问题与实验范围',1)
    event_path=ROOT/'results/s04_event_definition_audit/definition_sensitivity.csv'
    if event_path.exists():
        sensitivity=pd.read_csv(event_path)
        event_note="""## 补充：小时阈值跳变的标签审计

这部分只使用训练/验证期，未重训模型；上面的AP仍全部对应冻结的原标签。明确识别的“阈值下降、流量未升却触发事件”在验证期由716/8841（8.10%）降到平滑版本的45/6262（0.72%）。代理有效时间中的热点状态比例为9.70%和9.92%，没有通过大幅删除热点时长来达到这一变化。

平滑规则是在固定的训练期小时分位数中心之间做线性插值，不读取未来流量。它仍是候选定义，不能仅凭此审计认定更真实；分钟40附近的事件集中在多种定义下仍存在，需要继续核查数据生成/插补与真实交通周期。

"""+table(sensitivity)+"\n\n图和逐条诊断例子：`results/s04_event_definition_audit/`。\n\n"
        note=note.replace('## 后续实现路线',event_note+'## 后续实现路线',1)
    (ROOT/'reports/s04_direction_results.md').write_text(note,encoding='utf-8')
    print(primary.to_string(index=False))
    print('\nCorridor attribution:')
    print(comparisons.query("split=='development' and task=='corridor_expansion'").to_string(index=False))


if __name__=='__main__': main()

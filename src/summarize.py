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
    notes=['# 初步实验记录','',
      '这是 AI 辅助生成的实验记录，不是课程提交报告。指标来自本地实际运行，不代表最终模型效果。',
      '', '## 实验设置', '',
      '- 当前可获得的数据为 PEMS05 的 103 个固定节点；不是人口数据。不同实验按训练期质量筛选节点。',
      '- 对比小时历史窗口、小时近期窗口、日级长历史；预测跨度分别为 1/3/6 小时和 1/3/7 天。',
      '- 采用同一批最多 1,000 个训练时刻，各模型使用所有合格节点；验证和开发评估用全部合格时刻。',
      '- 训练/验证/评估按时间划分，跨边界标签窗口剔除。阈值、归一化、关联图只由训练期构造。',
      '- 2024 年未进入模型训练或效果评价。已经查看的 2019/2023 等评估窗口属于开发证据。',
      '- 绝对热点：训练流量整体第 90 百分位；相对热点：地点与日历分组内训练第 90 百分位。',
      '- 热点出现/消退目前是 t 与 t+h 的端点状态变化，不是完整事件、首次出现时间或持续长度。',
      '- 图是训练期去日历规律后的正相关图，不是道路拓扑。LagGraphNet 不是 STGCN 的复现。',
      '- 概率 cutoff 用验证集热点 F1 选择；神经网络用验证 BCE 选择 epoch，未全面调参。',
      '', '## 数据质量', '']
    q=json.loads((ROOT/'data/processed/quality.json').read_text())
    notes += [f'原始记录 {q["raw_rows"]:,} 行，去除重复 {q["duplicate_rows_removed"]} 行；发现原始时间回跳 {q["backwards_jumps"]} 次。',
              f'保守规则要求窗口内每条观测都存在且大于零：小时保留 {q["hourly"]["strict_fraction"]:.1%}，日级保留 {q["daily"]["strict_fraction"]:.1%}。'
              '这也会排除真实零值，并使日级分析倾向高流量、覆盖完整的节点。完整性规则接受零值的对照只能衡量敏感性，不能证明零值真实。',
              '', '## 每组实际样本', '']
    counts=[]
    for d,r in zip(dirs,runs):
        counts.append(dict(run=d.name,nodes=r['nodes'],train_origins=r['training_origin_count'],validation_origins=r['validation_origin_count'],evaluation_origins=r['evaluation_origin_count'],seconds=round(r['elapsed_seconds'],1)))
    notes += [markdown(pd.DataFrame(counts)), '', '## 代表性结果', '',
              '下列展示 3 小时 / 3 天预测，完整 1/3/6 小时和 1/3/7 天结果见 `../results/all_metrics.csv`。'
              'AP 是 average precision；不同标签定义和年份的正例率不同，不能直接用 AP 高低判断哪种问题更好。', '']
    for config in allrows.config.unique():
        for definition in ['absolute','relative']:
            subset=allrows[(allrows.config==config)&(allrows.definition==definition)&(allrows.horizon==3)&(allrows['mask']=='strict')&(allrows.experiment_tag=='pilot')]
            if not len(subset):continue
            notes += [f'### {config} / {definition}', '', f'正例比例 {subset.positive_rate.mean():.1%}；以下指标为已完成种子的均值。', '']
            cols=['hotspot_ap','hotspot_f1','transition_macro_f1','emergence_ap','dissipation_ap']
            avg=subset.groupby('model')[cols].mean().round(3).reset_index()
            notes += [markdown(avg),'']
    extended=allrows[allrows.experiment_tag!='pilot']
    if len(extended):
        notes += ['## 验证曲线驱动的训练预算检查', '',
                  '12-epoch 近期小时实验中三个神经模型的最低验证 BCE 都出现在第 12 轮。因此另开 extended60 实验：'
                  '保持 seed 42、同一批训练时刻和网络结构，只增加到 60 epochs；仍按验证 BCE 选最佳 epoch。'
                  '不与原始 12-epoch 多种子均值混合。这是开发阶段检查，不是最终测试。', '',
                  markdown(extended[extended.horizon==3][['experiment_tag','model','definition','hotspot_ap','hotspot_f1','transition_macro_f1']]),'']
    notes += ['## 零值处理敏感性', '',
              '日级 strict 与 complete 两种规则会改变合格节点集合、训练标签和评价样本。以下是整条处理流程的敏感性，'
              '不是在完全相同样本上的因果对照；complete 中零值仍可能是假缺测。', '']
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
        notes += ['## 成对时间块不确定性', '',
                  '近期小时实验、seed 42、3 小时预测。按连续 7 天分块，整块重采样 500 次，保留节点间及块内时间关联。'
                  '区间仅反映该已拟合模型的评估时段采样差异，不包括重新训练不确定性，也不是完整跨年泛化证明。'
                  '保存的概率为 float16，重新阈值化可能产生微小量化差异。', '',markdown(pd.DataFrame(cis)), '']
    notes += ['## 诊断图', '',
              '近期小时实验 seed 42 的初始 12-epoch 设置：左侧绝对热点与右侧相对热点的 AP 不能直接当作同一任务比较。',
              '![Average precision](figures/hourly_recent_average_precision.png)', '',
              '固定展示评估期第一周、全部合格传感器。横轴是预测起点，颜色是 3 小时后热点状态；灰色为无可靠标签。不是地理地图。',
              '![Hotspot sequence](figures/hotspot_time_example.png)', '']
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
    notes += ['## 如何理解这些基础结果', '',
       '- 绝对热点往往集中于固定的繁忙节点，周周期基线可能很强。预测出热点不等于预测到新的时空变化。',
       '- 相对热点按训练期参照定义；跨年后正例比例可能变化，日级结果尤其需要检查长期增长或分布漂移。',
       '- 初版神经模型只做了很小的训练预算，差于树模型不意味着 GNN 不适用；也不能因为加入图就宣称创新或提升。',
       '- 联合模型同时加入转变加权和辅助流量回归，尚未分别消融，不能把改进归因于其中某一个组件。',
       '- cutoff 按热点状态 F1 选择，并非按转变指标选择；状态预测、排序质量与转变宏 F1 的优劣可能不同。',
       '- 当前结果不支持关于真实道路连接、热点地理迁移、拥堵、人口活动的结论。',
       '', '## 下一轮建议', '',
       '1. 先确定有实际解释的热点候选定义，并检验各年标签比例、持续时间及地域覆盖；保留多定义敏感性结果。',
       '2. 在开发验证集上增加训练预算和时序编码能力；分别检验图邻居、转变加权、辅助回归的贡献。',
       '3. 构造连续热点事件，加入首次出现/结束时间、持续时间、提前预警和误报评价。',
       '4. 获取并核验坐标，之后才能研究固定道路区域的热点分布和空间变化。',
       '5. 复现至少一个已有 STGNN，使用多个随机种子和同等调参预算；最终再使用保留的 2024 年数据。',
       '', '相关方法与链接见 [literature_notes.md](literature_notes.md)。']
    (report/'results_summary.md').write_text('\n'.join(notes))
    print('Wrote reports/results_summary.md and diagnostic figures')


if __name__=='__main__':main()

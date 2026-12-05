# Traffic Volume Forecasting with a Graph Neural Network

能否根据附近站点最近的车流变化，提前预测本站下一个 15 分钟会经过多少辆车？本项目在加州湾区 PeMS District 4 的 1,256 个观测站上研究这个问题。每个站点有 30 天的车流历史；模型的任务是判断本站的周期规律之外，邻站还能提供多少预测信息。

## 模型设计

以早上 8:00 的预测为例，模型先把本站最近两小时的车流曲线与过去 30 天的相似时段比较，单独考虑前几个星期的同一时刻。接着，它在数据作者提供的地理邻接矩阵中，用训练期数据筛选对本站下一时段有预测力的邻站。节点交换近期流量增减和相对历史同期的偏差，经过两轮消息传递，直接预测 8:00–8:15 的车流量。边表示观测站之间的预测关联，行车方向和因果传播需要另外验证。

## 测试结果

使用 2021 年至 2023 年上半年训练，2023 年下半年选模型，2024–2025 年测试。下表报告相同 6,673,506 个有效站点－时刻的平均绝对误差，单位是辆/站/15 分钟。神经模型取两个随机种子各自误差的平均值。

| 方法 | 两年 MAE |
| --- | ---: |
| 整月岭回归 | 29.79 |
| 同结构模型，关闭邻站消息 | 27.43 |
| **预测关联加权 GNN** | **26.88** |

完整模型比岭回归降低 9.76% 的误差。保留时间编码和训练设置，仅开启站间通信带来的降幅为 2.01%。

## 从哪里读代码

- [历史特征和建图](src/s04_weekly_messages.py) 根据近期轨迹匹配历史时段，并估计邻站间的预测关联。
- [GNN 与无图对照](src/s04_weekly_gnn.py) 包含节点编码、消息传递、训练和按时间分段的评估。
- [整月岭回归](src/s04_full_lag_ridge.py)、[LSTM](src/s04_monthly_neural.py) 和 [ARIMA / ARX](src/s04_matched_classical.py) 是对照方法。
- [配对评估](src/s04_weekly_evaluate.py) 汇总误差；[高流量新发评估](src/s04_neighbor_onset.py) 检查附近已出现高流量时的预报效果。

## 运行当前模型

在仓库根目录创建 Python 虚拟环境，然后运行 `python -m pip install -r requirements.lock.txt`。原始输入为 2020–2025 年的年度车流文件，放在 `pems04/pems04_YYYY_flow.csv`。还需要研究组对齐后的站点图 `results/s04_core_inventory_2023/author_graph_2023.npz`，其中包含按相同顺序排列的 `station_ids` 和 `adjacency`。2020 年末的数据用于构造首批样本的历史窗口。[EvoXXLTraffic 数据源](https://huggingface.co/datasets/yind7/EvoXXLTraffic)

已有组内预处理目录 `results/s04_flow_forecast_v1/` 和 `results/s04_long_history_v1/` 的同学，可直接从特征构建开始：

```bash
python src/s04_weekly_messages.py
python src/s04_weekly_gnn.py
```

从年度文件和对齐图重新生成这些目录时，先依次运行 `s04_flow_panel.py`、`s04_flow_forecast.py`、`s04_long_panel.py`、`s04_long_models.py`、`s04_full_lag_ridge.py` 和 `s04_monthly_neural.py GNN`（脚本均位于 `src/`）。特征和模型权重会写入本地 `results/`。

# 家庭电力消耗多变量时间序列预测实验报告

> 学生姓名、学号、贡献说明请在提交前填写。本文实验代码与数据处理流程均由脚本自动复现；报告文字使用 AI 辅助整理，并保留必要参考文献。

## 1. 问题介绍

本项目使用 UCI Machine Learning Repository 的 Individual Household Electric Power Consumption 数据集，并融合 Météo-France 月度天气数据，对法国一户家庭的日级总有功功率进行多变量时间序列预测。预测目标为未来每日 `global_active_power` 曲线。按照课程要求，输入为过去 90 天的多变量序列，分别预测未来 90 天和 365 天；两个预测长度分别训练，参数不共用。

本次重跑采用 Linux + NVIDIA A100 GPU + Python/PyTorch 环境。环境记录为：Python 3.10.12，PyTorch 2.8.0+cu129，CUDA 12.9，GPU NVIDIA A100-SXM4-40GB。

## 2. 模型

### 2.1 数据预处理

原始电力数据粒度为 1 分钟，时间范围为 2006-12-16 至 2010-11-26。预处理时将分钟级数据聚合为日级数据：`global_active_power`、`global_reactive_power`、`sub_metering_1`、`sub_metering_2`、`sub_metering_3` 按天求和，`voltage` 与 `global_intensity` 按天求均值，并构造：

```text
sub_metering_remainder = global_active_power * 1000 / 60
                         - sub_metering_1 - sub_metering_2 - sub_metering_3
```

天气数据选用 PARIS-MONTSOURIS 站，提取 `RR`、`NBJRR1`、`NBJRR5`、`NBJRR10`、`NBJBROU`。其中 `RR` 按作业说明除以 10。月度气象变量扩展到对应月份的每日样本，同时加入月份、星期、年内日和周末等周期性特征。

样本构造沿用原项目：`input_window = 90`，`horizons = [90, 365]`，按时间顺序划分 train/test，并从训练样本尾部切出验证集。输入特征和目标值使用 `MinMaxScaler(feature_range=(0, 1))` 等价公式缩放，min/max 只在训练样本拟合；验证集和测试集只使用训练阶段得到的 min/max 进行变换，不重新拟合且不裁剪，避免测试集泄漏。

### 2.2 LSTM

LSTM 模型使用单层 LSTM 编码 `90 × 20` 的输入序列，再通过线性层直接输出未来 90 天或 365 天预测向量。该模型作为循环神经网络基线，考察门控记忆机制对用电序列的拟合能力。

### 2.3 Transformer

Transformer 模型采用 Encoder-only 结构。输入特征先投影到 `d_model=16` 的隐藏空间并加入正余弦位置编码，然后通过单层自注意力 Encoder 和前馈网络建模日期之间的依赖，最后展平并用线性层输出多步预测。

### 2.4 FD-DA-Net 改进模型

开放题将原 CNN-Transformer 替换为 FD-DA-Net（Frequency-Domain Dynamic Attention Network）。该模型包含三类特征源：时域 LSTM 分支提取局部连续变化，频域 FFT 分支提取周期和全局趋势，频域自注意力分支在频域中对 Q/K/V 做逐元素交互，再通过 IFFT 回到时域。最后使用轻量级门控网络对三路特征进行 softmax 加权融合，使模型可根据输入样本在局部时序、全局周期和频域增强之间自适应分配权重。该结构保留长序列建模能力，同时把注意力核心计算放在 FFT 域中，目标是降低传统时域注意力的二次复杂度压力。

## 3. 结果与分析

本次实验将每轮训练上限从原来的 6 epoch 改为 100 epoch，并启用 early stopping：验证集损失连续 15 个 epoch 未改善时停止，恢复验证集最优权重。每个模型、每个预测长度均使用 5 个随机种子 `[7, 11, 13, 17, 19]` 独立训练；最大训练预算为 `3 × 2 × 5 × 100 = 3000` epoch，实际训练轮数由早停决定。评价指标为课程要求的 MSE 与 MAE，并报告 mean±std。本文未新增 RMSE_kWh / MAE_kWh 等辅助指标，以下表格均为强制指标 MSE/MAE。

| 模型 | 预测长度 | 实验轮数 | MSE mean±std | MAE mean±std |
|---|---:|---:|---:|---:|
| LSTM | 90天 | 5 | 194181.813 ± 7986.170 | 324.838 ± 10.096 |
| Transformer | 90天 | 5 | 251536.459 ± 10966.242 | 385.496 ± 10.802 |
| FD-DA-Net | 90天 | 5 | 275458.410 ± 29798.614 | 397.175 ± 21.233 |
| LSTM | 365天 | 5 | 187256.696 ± 1223.657 | 318.225 ± 1.353 |
| Transformer | 365天 | 5 | 265277.138 ± 22081.374 | 395.518 ± 20.037 |
| FD-DA-Net | 365天 | 5 | 285879.256 ± 9671.865 | 416.073 ± 7.752 |

在 90 天预测任务中，按平均 MSE 计算表现最好的方法为 LSTM，平均 MSE 为 194181.813，平均 MAE 为 324.838。

在 365 天预测任务中，按平均 MSE 计算表现最好的方法为 LSTM，平均 MSE 为 187256.696，平均 MAE 为 318.225。

预测曲线和指标对比如下：

![90天预测对比](figures/comparison_h90.png)

![365天预测对比](figures/comparison_h365.png)

![MSE指标对比](figures/metrics_mse.png)

从结果可以观察到，长期预测通常更难维持日级波动与季节趋势，因此 365 天任务对模型稳定性要求更高。LSTM 将历史窗口压缩为隐状态，输出通常更平滑；Transformer 可直接建模输入窗口内任意日期关系，但在小样本日级数据上对初始化更敏感；FD-DA-Net 通过时域、频域和频域注意力三路融合引入周期性归纳偏置，结构上更适合同时处理局部连续性、长期周期和突发波动。

## 4. 讨论

本实验主要难点包括：分钟级缺失值和日级聚合会影响指标尺度；日级样本总量为 1442 天，深度模型容易出现过拟合或训练不稳定；天气数据为月度频率，对每日用电变化的解释能力有限。后续可以加入节假日特征、更高频天气变量、学习率调度、多尺度窗口，或尝试 Informer、Autoformer 等长序列预测结构。

## 参考文献

[1] UCI Machine Learning Repository. Individual Household Electric Power Consumption. https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

[2] Météo-France / data.gouv.fr. Données climatologiques de base mensuelles. https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-mensuelles

[3] Hochreiter, S., & Schmidhuber, J. Long Short-Term Memory. Neural Computation, 1997.

[4] Vaswani, A., et al. Attention Is All You Need. NeurIPS, 2017.

[5] Bai, S., Kolter, J. Z., & Koltun, V. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv, 2018.

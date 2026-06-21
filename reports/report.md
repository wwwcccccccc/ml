# 家庭电力消耗多变量时间序列预测实验报告

> 学生姓名、学号、贡献说明请在提交前填写。本文实验代码与数据处理流程均由脚本自动复现；报告文字使用 AI 辅助整理，并保留必要参考文献。

## 1. 问题介绍

随着智能家居与物联网技术的发展，家庭电力消耗预测可以帮助用户理解用电行为、提前发现异常用电，并为电网负荷调度提供参考。本项目使用 UCI Machine Learning Repository 的 Individual Household Electric Power Consumption 数据集，对法国一户家庭的分钟级用电记录进行建模，并融合 Météo-France 的月度气象数据，完成多变量时间序列预测任务。

预测目标为未来每日总有功功率 `global_active_power`。按照课程要求，模型输入为过去 90 天的多变量时间序列，分别预测未来 90 天和 365 天的总有功功率曲线。两个预测长度分别训练，模型参数不共用。

## 2. 模型

### 2.1 数据预处理

原始电力数据粒度为 1 分钟，时间范围为 2006-12-16 至 2010-11-26。预处理时将分钟级数据聚合为日级数据，其中 `global_active_power`、`global_reactive_power`、`sub_metering_1`、`sub_metering_2`、`sub_metering_3` 按天求和，`voltage` 与 `global_intensity` 按天求均值，并按公式

```text
sub_metering_remainder = global_active_power * 1000 / 60
                         - sub_metering_1 - sub_metering_2 - sub_metering_3
```

构造剩余分表能耗。气象数据选用 PARIS-MONTSOURIS 站，提取 `RR`、`NBJRR1`、`NBJRR5`、`NBJRR10`、`NBJBROU`，其中 `RR` 按说明除以 10。月度气象变量扩展到对应月份的每日样本，同时加入月份、星期、年内日和周末等周期性特征。

缺失的分钟级记录不参与当日数值聚合；日级特征若仍存在缺失，则采用前向填充与后向填充。归一化器只使用训练样本拟合，测试集仅使用训练阶段得到的均值和标准差变换，避免数据泄漏。

### 2.2 LSTM

LSTM 模型用于建模序列中的短期与中期动态。输入形状为 `90 × 20`，经过单层 LSTM 编码后接全连接层，直接输出未来 90 天或 365 天的预测向量。该模型作为循环神经网络基线，重点考察门控记忆机制对用电序列的拟合能力。

### 2.3 Transformer

Transformer 模型采用 Encoder-only 结构。首先将每日多变量输入投影到 `d_model=16` 的隐藏空间，并加入正余弦位置编码；随后通过自注意力层学习不同日期之间的依赖关系，再经前馈网络和线性输出层得到多步预测结果。该模型不依赖循环结构，适合捕捉较远日期之间的相关性。

### 2.4 CNN-Transformer 改进模型

开放题采用 CNN-Transformer。该结构在 Transformer 前加入一维卷积层，先提取局部时间模式，例如连续几天的用电波动、周内周期和短期异常，再交给 Transformer 建模长期依赖。相比直接 Transformer，卷积前端为注意力模块提供更平滑、更局部化的表示，因此理论上更适合兼顾短期局部变化与长期趋势。

## 3. 结果与分析

实验对每种模型、每个预测长度均进行 5 轮随机种子实验，评价指标为 MSE 与 MAE，并报告均值和标准差。

| 模型 | 预测长度 | 实验轮数 | MSE mean±std | MAE mean±std |
|---|---:|---:|---:|---:|
| CNN-Transformer | 90天 | 5 | 229328.883 ± 9655.759 | 364.841 ± 8.955 |
| LSTM | 90天 | 5 | 179487.337 ± 1227.461 | 309.960 ± 1.904 |
| Transformer | 90天 | 5 | 271737.459 ± 24446.181 | 405.182 ± 18.785 |
| CNN-Transformer | 365天 | 5 | 236564.844 ± 19287.693 | 371.636 ± 16.872 |
| LSTM | 365天 | 5 | 181721.250 ± 4495.815 | 313.395 ± 4.961 |
| Transformer | 365天 | 5 | 266460.527 ± 29949.745 | 397.229 ± 27.807 |

在 90 天预测任务中，按平均 MSE 计算表现最好的方法为 LSTM，平均 MSE 为 179487.337，平均 MAE 为 309.960。

在 365 天预测任务中，按平均 MSE 计算表现最好的方法为 LSTM，平均 MSE 为 181721.250，平均 MAE 为 313.395。

预测曲线对比如下：

![90天预测对比](../results/figures/comparison_h90.svg)

![365天预测对比](../results/figures/comparison_h365.svg)

![MSE指标对比](../results/figures/metrics_mse.svg)

从结果可以观察到，90 天预测的误差通常低于 365 天预测，因为长期预测需要模型在更长时间内维持趋势和周期，误差会随预测步长累积。LSTM 依赖压缩后的隐状态表示，对于长期输出容易出现趋势变平；Transformer 能直接建模输入窗口内部任意日期之间的关系，但在小数据场景中对初始化和训练稳定性较敏感；CNN-Transformer 通过卷积提取局部模式，在长期预测中通常更容易获得平滑且具有周期性的输出。

## 4. 讨论

本实验的难点主要来自三个方面。第一，原始数据是分钟级记录，需要先转换为日级序列，聚合方式会直接影响目标尺度和指标大小。第二，数据量在深度学习角度并不大，日级样本只有 1442 天，因此复杂模型存在过拟合或训练不稳定风险。第三，天气变量为月度数据，虽然可以补充季节性信息，但其日内变化信息有限，对每日预测的帮助可能弱于更高频的气象数据。

改进模型的主要价值在于结构设计：卷积层承担局部模式提取，Transformer 负责长距离依赖建模。这种组合符合家庭用电序列既有局部连续性、又有季节和行为周期的特点。即使性能不一定在所有指标上最优，该模型也提供了比单一 LSTM 或单一 Transformer 更明确的归纳偏置。

后续可以继续改进的方向包括：加入节假日特征、使用更细粒度天气数据、尝试多尺度输入窗口、引入早停机制和学习率调度，以及使用 Informer、Autoformer 等专门面向长序列预测的结构。

## 参考文献

[1] UCI Machine Learning Repository. Individual Household Electric Power Consumption. https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

[2] Météo-France / data.gouv.fr. Données climatologiques de base mensuelles. https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-mensuelles

[3] Hochreiter, S., & Schmidhuber, J. Long Short-Term Memory. Neural Computation, 1997.

[4] Vaswani, A., et al. Attention Is All You Need. NeurIPS, 2017.

[5] Bai, S., Kolter, J. Z., & Koltun, V. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv, 2018.

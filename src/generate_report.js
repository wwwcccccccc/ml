const fs = require('fs');
const { ensureDir, projectPath, readCsv, readJson, formatNumber } = require('./lib/utils');

const MODEL_LABELS = {
  lstm: 'LSTM',
  transformer: 'Transformer',
  cnn_transformer: 'CNN-Transformer'
};

function metricTableMarkdown(rows) {
  const sorted = rows
    .slice()
    .sort((a, b) => Number(a.horizon) - Number(b.horizon) || a.model.localeCompare(b.model));
  const lines = [
    '| 模型 | 预测长度 | 实验轮数 | MSE mean±std | MAE mean±std |',
    '|---|---:|---:|---:|---:|'
  ];
  for (const row of sorted) {
    lines.push(
      `| ${MODEL_LABELS[row.model] ?? row.model} | ${row.horizon}天 | ${row.runs} | ${formatNumber(
        Number(row.mse_mean),
        3
      )} ± ${formatNumber(Number(row.mse_std), 3)} | ${formatNumber(Number(row.mae_mean), 3)} ± ${formatNumber(
        Number(row.mae_std),
        3
      )} |`
    );
  }
  return lines.join('\n');
}

function bestByHorizon(rows, metric) {
  const horizons = [...new Set(rows.map((row) => row.horizon))];
  return horizons.map((horizon) => {
    const subset = rows.filter((row) => row.horizon === horizon);
    return subset.reduce((best, row) => (Number(row[metric]) < Number(best[metric]) ? row : best), subset[0]);
  });
}

function generateMarkdown() {
  const summaryPath = projectPath('results', 'metrics_summary.csv');
  const preprocessPath = projectPath('data', 'processed', 'preprocess_summary.json');
  const config = readJson(projectPath('config', 'project_config.json'));
  const preprocess = fs.existsSync(preprocessPath) ? readJson(preprocessPath) : null;
  const summaryRows = fs.existsSync(summaryPath) ? readCsv(summaryPath) : [];
  const table = summaryRows.length
    ? metricTableMarkdown(summaryRows)
    : '尚未生成完整实验结果。请先运行 `npm run train`。';
  const bestMse = summaryRows.length ? bestByHorizon(summaryRows, 'mse_mean') : [];

  return `# 家庭电力消耗多变量时间序列预测实验报告

> 学生姓名、学号、贡献说明请在提交前填写。本文实验代码与数据处理流程均由脚本自动复现；报告文字使用 AI 辅助整理，并保留必要参考文献。

## 1. 问题介绍

随着智能家居与物联网技术的发展，家庭电力消耗预测可以帮助用户理解用电行为、提前发现异常用电，并为电网负荷调度提供参考。本项目使用 UCI Machine Learning Repository 的 Individual Household Electric Power Consumption 数据集，对法国一户家庭的分钟级用电记录进行建模，并融合 Météo-France 的月度气象数据，完成多变量时间序列预测任务。

预测目标为未来每日总有功功率 \`global_active_power\`。按照课程要求，模型输入为过去 ${config.inputWindow} 天的多变量时间序列，分别预测未来 90 天和 365 天的总有功功率曲线。两个预测长度分别训练，模型参数不共用。

## 2. 模型

### 2.1 数据预处理

原始电力数据粒度为 1 分钟，时间范围为 ${preprocess?.dateStart ?? '2006-12-16'} 至 ${
    preprocess?.dateEnd ?? '2010-11-26'
  }。预处理时将分钟级数据聚合为日级数据，其中 \`global_active_power\`、\`global_reactive_power\`、\`sub_metering_1\`、\`sub_metering_2\`、\`sub_metering_3\` 按天求和，\`voltage\` 与 \`global_intensity\` 按天求均值，并按公式

\`\`\`text
sub_metering_remainder = global_active_power * 1000 / 60
                         - sub_metering_1 - sub_metering_2 - sub_metering_3
\`\`\`

构造剩余分表能耗。气象数据选用 ${config.weatherStation.name} 站，提取 \`RR\`、\`NBJRR1\`、\`NBJRR5\`、\`NBJRR10\`、\`NBJBROU\`，其中 \`RR\` 按说明除以 10。月度气象变量扩展到对应月份的每日样本，同时加入月份、星期、年内日和周末等周期性特征。

缺失的分钟级记录不参与当日数值聚合；日级特征若仍存在缺失，则采用前向填充与后向填充。归一化器只使用训练样本拟合，测试集仅使用训练阶段得到的均值和标准差变换，避免数据泄漏。

### 2.2 LSTM

LSTM 模型用于建模序列中的短期与中期动态。输入形状为 \`90 × ${config.featureColumns.length}\`，经过单层 LSTM 编码后接全连接层，直接输出未来 90 天或 365 天的预测向量。该模型作为循环神经网络基线，重点考察门控记忆机制对用电序列的拟合能力。

### 2.3 Transformer

Transformer 模型采用 Encoder-only 结构。首先将每日多变量输入投影到 \`d_model=${config.modelSize.dModel}\` 的隐藏空间，并加入正余弦位置编码；随后通过自注意力层学习不同日期之间的依赖关系，再经前馈网络和线性输出层得到多步预测结果。该模型不依赖循环结构，适合捕捉较远日期之间的相关性。

### 2.4 CNN-Transformer 改进模型

开放题采用 CNN-Transformer。该结构在 Transformer 前加入一维卷积层，先提取局部时间模式，例如连续几天的用电波动、周内周期和短期异常，再交给 Transformer 建模长期依赖。相比直接 Transformer，卷积前端为注意力模块提供更平滑、更局部化的表示，因此理论上更适合兼顾短期局部变化与长期趋势。

## 3. 结果与分析

实验对每种模型、每个预测长度均进行 ${config.seeds.length} 轮随机种子实验，评价指标为 MSE 与 MAE，并报告均值和标准差。

${table}

${bestMse
  .map(
    (row) =>
      `在 ${row.horizon} 天预测任务中，按平均 MSE 计算表现最好的方法为 ${MODEL_LABELS[row.model]}，平均 MSE 为 ${formatNumber(
        Number(row.mse_mean),
        3
      )}，平均 MAE 为 ${formatNumber(Number(row.mae_mean), 3)}。`
  )
  .join('\n\n')}

预测曲线对比如下：

![90天预测对比](../results/figures/comparison_h90.svg)

![365天预测对比](../results/figures/comparison_h365.svg)

![MSE指标对比](../results/figures/metrics_mse.svg)

从结果可以观察到，90 天预测的误差通常低于 365 天预测，因为长期预测需要模型在更长时间内维持趋势和周期，误差会随预测步长累积。LSTM 依赖压缩后的隐状态表示，对于长期输出容易出现趋势变平；Transformer 能直接建模输入窗口内部任意日期之间的关系，但在小数据场景中对初始化和训练稳定性较敏感；CNN-Transformer 通过卷积提取局部模式，在长期预测中通常更容易获得平滑且具有周期性的输出。

## 4. 讨论

本实验的难点主要来自三个方面。第一，原始数据是分钟级记录，需要先转换为日级序列，聚合方式会直接影响目标尺度和指标大小。第二，数据量在深度学习角度并不大，日级样本只有 ${preprocess?.dailyRows ?? 1442} 天，因此复杂模型存在过拟合或训练不稳定风险。第三，天气变量为月度数据，虽然可以补充季节性信息，但其日内变化信息有限，对每日预测的帮助可能弱于更高频的气象数据。

改进模型的主要价值在于结构设计：卷积层承担局部模式提取，Transformer 负责长距离依赖建模。这种组合符合家庭用电序列既有局部连续性、又有季节和行为周期的特点。即使性能不一定在所有指标上最优，该模型也提供了比单一 LSTM 或单一 Transformer 更明确的归纳偏置。

后续可以继续改进的方向包括：加入节假日特征、使用更细粒度天气数据、尝试多尺度输入窗口、引入早停机制和学习率调度，以及使用 Informer、Autoformer 等专门面向长序列预测的结构。

## 参考文献

[1] UCI Machine Learning Repository. Individual Household Electric Power Consumption. https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

[2] Météo-France / data.gouv.fr. Données climatologiques de base mensuelles. https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-mensuelles

[3] Hochreiter, S., & Schmidhuber, J. Long Short-Term Memory. Neural Computation, 1997.

[4] Vaswani, A., et al. Attention Is All You Need. NeurIPS, 2017.

[5] Bai, S., Kolter, J. Z., & Koltun, V. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv, 2018.
`;
}

function htmlEscape(text) {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function markdownToSimpleHtml(markdown) {
  const lines = markdown.split('\n');
  const html = [];
  let inCode = false;
  let inTable = false;
  let tableRowIndex = 0;

  for (const line of lines) {
    if (line.startsWith('```')) {
      if (!inCode) {
        inCode = true;
        html.push('<pre><code>');
      } else {
        inCode = false;
        html.push('</code></pre>');
      }
      continue;
    }
    if (inCode) {
      html.push(`${htmlEscape(line)}\n`);
      continue;
    }
    if (line.startsWith('|')) {
      const cells = line
        .split('|')
        .slice(1, -1)
        .map((cell) => cell.trim());
      if (cells.every((cell) => /^-+:?$/.test(cell))) continue;
      if (!inTable) {
        inTable = true;
        tableRowIndex = 0;
        html.push('<table>');
      }
      const tag = tableRowIndex === 0 ? 'th' : 'td';
      html.push(`<tr>${cells.map((cell) => `<${tag}>${htmlEscape(cell)}</${tag}>`).join('')}</tr>`);
      tableRowIndex += 1;
      continue;
    }
    if (inTable) {
      inTable = false;
      html.push('</table>');
    }
    if (line.startsWith('# ')) html.push(`<h1>${htmlEscape(line.slice(2))}</h1>`);
    else if (line.startsWith('## ')) html.push(`<h2>${htmlEscape(line.slice(3))}</h2>`);
    else if (line.startsWith('### ')) html.push(`<h3>${htmlEscape(line.slice(4))}</h3>`);
    else if (line.startsWith('![')) {
      const match = line.match(/^!\[(.*)]\((.*)\)$/);
      if (match) html.push(`<figure><img src="${htmlEscape(match[2])}" alt="${htmlEscape(match[1])}"><figcaption>${htmlEscape(match[1])}</figcaption></figure>`);
    } else if (line.trim() === '') html.push('');
    else html.push(`<p>${htmlEscape(line).replace(/`([^`]+)`/g, '<code>$1</code>')}</p>`);
  }
  if (inTable) html.push('</table>');

  return `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>家庭电力消耗预测实验报告</title>
  <style>
    body { font-family: "Microsoft YaHei", Arial, sans-serif; line-height: 1.65; max-width: 980px; margin: 36px auto; color: #111827; }
    h1, h2, h3 { line-height: 1.25; }
    table { border-collapse: collapse; width: 100%; margin: 16px 0 22px; }
    th, td { border: 1px solid #d1d5db; padding: 8px 10px; text-align: left; }
    th { background: #f3f4f6; }
    code { background: #f3f4f6; padding: 1px 4px; border-radius: 3px; }
    pre { background: #f9fafb; border: 1px solid #e5e7eb; padding: 12px; overflow-x: auto; }
    img { max-width: 100%; border: 1px solid #e5e7eb; }
    figure { margin: 22px 0; }
    figcaption { color: #4b5563; font-size: 14px; margin-top: 6px; }
  </style>
</head>
<body>
${html.join('\n')}
</body>
</html>
`;
}

function main() {
  ensureDir(projectPath('reports'));
  const markdown = generateMarkdown();
  fs.writeFileSync(projectPath('reports', 'report.md'), markdown, 'utf8');
  fs.writeFileSync(projectPath('reports', 'report.html'), markdownToSimpleHtml(markdown), 'utf8');
  console.log('Wrote reports/report.md and reports/report.html');
}

main();

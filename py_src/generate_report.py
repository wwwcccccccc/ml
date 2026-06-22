from __future__ import annotations

import html
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Sequence

from PIL import Image, ImageDraw, ImageFont

from .data import project_path, read_csv, read_json


MODEL_LABELS = {
    "lstm": "LSTM",
    "transformer": "Transformer",
    "fd_da_net": "FD-DA-Net",
    "cnn_transformer": "CNN-Transformer (历史结果)",
}


def load_font(candidates: Sequence[str], size: int) -> ImageFont.FreeTypeFont:
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return load_font(
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf" if bold else "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        ],
        size,
    )


def cjk_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return load_font(
        [
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            "/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf",
        ],
        size,
    )


def char_font(char: str, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    if ord(char) < 256 or char in "±×[]()/_.+-:=,% ":
        return font(size, bold)
    return cjk_font(size, bold)


def text_width(draw: ImageDraw.ImageDraw, text: str, size: int, bold: bool = False) -> float:
    return sum(draw.textlength(char, font=char_font(char, size, bold)) for char in text)


def draw_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int | float, int | float],
    text: str,
    size: int,
    bold: bool = False,
    fill: str = "#111827",
) -> float:
    x, y = xy
    cursor = float(x)
    for char in text:
        selected_font = char_font(char, size, bold)
        draw.text((cursor, y), char, fill=fill, font=selected_font)
        cursor += draw.textlength(char, font=selected_font)
    return cursor - float(x)


def format_number(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def ordered_summary_rows() -> List[Dict[str, str]]:
    rows = read_csv(project_path("results", "metrics_summary.csv"))
    order = {"lstm": 0, "transformer": 1, "fd_da_net": 2, "cnn_transformer": 3}
    return sorted(rows, key=lambda row: (int(row["horizon"]), order.get(str(row["model"]), 99)))


def metric_table_markdown(rows: Sequence[Dict[str, str]]) -> str:
    lines = [
        "| 模型 | 预测长度 | 实验轮数 | MSE mean±std | MAE mean±std |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {MODEL_LABELS[row['model']]} | {row['horizon']}天 | {row['runs']} | "
            f"{format_number(float(row['mse_mean']))} ± {format_number(float(row['mse_std']))} | "
            f"{format_number(float(row['mae_mean']))} ± {format_number(float(row['mae_std']))} |"
        )
    return "\n".join(lines)


def best_by_horizon(rows: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    best_rows = []
    for horizon in sorted({int(row["horizon"]) for row in rows}):
        subset = [row for row in rows if int(row["horizon"]) == horizon]
        best_rows.append(min(subset, key=lambda row: float(row["mse_mean"])))
    return best_rows


def copy_report_figures() -> None:
    figures_dir = project_path("reports", "figures")
    figures_dir.mkdir(parents=True, exist_ok=True)
    for name in ["comparison_h90.png", "comparison_h365.png", "metrics_mse.png"]:
        shutil.copy2(project_path("results", "figures", name), figures_dir / name)


def generate_markdown() -> str:
    config = read_json(project_path("config", "project_config.json"))
    preprocess = read_json(project_path("data", "processed", "preprocess_summary.json"))
    env_info = read_json(project_path("results", "environment.json"))
    rows = ordered_summary_rows()
    table = metric_table_markdown(rows)
    epochs = int(config["epochs"]["lstm"])
    total_epochs = len(config["horizons"]) * len(config["seeds"]) * 3 * epochs
    best_notes = "\n\n".join(
        f"在 {row['horizon']} 天预测任务中，按平均 MSE 计算表现最好的方法为 {MODEL_LABELS[row['model']]}，"
        f"平均 MSE 为 {format_number(float(row['mse_mean']))}，平均 MAE 为 {format_number(float(row['mae_mean']))}。"
        for row in best_by_horizon(rows)
    )

    return f"""# 家庭电力消耗多变量时间序列预测实验报告

> 学生姓名、学号、贡献说明请在提交前填写。本文实验代码与数据处理流程均由脚本自动复现；报告文字使用 AI 辅助整理，并保留必要参考文献。

## 1. 问题介绍

本项目使用 UCI Machine Learning Repository 的 Individual Household Electric Power Consumption 数据集，并融合 Météo-France 月度天气数据，对法国一户家庭的日级总有功功率进行多变量时间序列预测。预测目标为未来每日 `global_active_power` 曲线。按照课程要求，输入为过去 {config['inputWindow']} 天的多变量序列，分别预测未来 90 天和 365 天；两个预测长度分别训练，参数不共用。

本次重跑采用 Linux + NVIDIA A100 GPU + Python/PyTorch 环境。环境记录为：Python {env_info['python']}，PyTorch {env_info['pytorch']}，CUDA {env_info['torch_cuda']}，GPU {env_info['gpu_name']}。

## 2. 模型

### 2.1 数据预处理

原始电力数据粒度为 1 分钟，时间范围为 {preprocess['dateStart']} 至 {preprocess['dateEnd']}。预处理时将分钟级数据聚合为日级数据：`global_active_power`、`global_reactive_power`、`sub_metering_1`、`sub_metering_2`、`sub_metering_3` 按天求和，`voltage` 与 `global_intensity` 按天求均值，并构造：

```text
sub_metering_remainder = global_active_power * 1000 / 60
                         - sub_metering_1 - sub_metering_2 - sub_metering_3
```

天气数据选用 {config['weatherStation']['name']} 站，提取 `RR`、`NBJRR1`、`NBJRR5`、`NBJRR10`、`NBJBROU`。其中 `RR` 按作业说明除以 10。月度气象变量扩展到对应月份的每日样本，同时加入月份、星期、年内日和周末等周期性特征。

样本构造沿用原项目：`input_window = {config['inputWindow']}`，`horizons = {config['horizons']}`，按时间顺序划分 train/test，并从训练样本尾部切出验证集。输入特征和目标值使用 `MinMaxScaler(feature_range=(0, 1))` 等价公式缩放，min/max 只在训练样本拟合；验证集和测试集只使用训练阶段得到的 min/max 进行变换，不重新拟合且不裁剪，避免测试集泄漏。

### 2.2 LSTM

LSTM 模型使用单层 LSTM 编码 `90 × {len(config['featureColumns'])}` 的输入序列，再通过线性层直接输出未来 90 天或 365 天预测向量。该模型作为循环神经网络基线，考察门控记忆机制对用电序列的拟合能力。

### 2.3 Transformer

Transformer 模型采用 Encoder-only 结构。输入特征先投影到 `d_model={config['modelSize']['dModel']}` 的隐藏空间并加入正余弦位置编码，然后通过单层自注意力 Encoder 和前馈网络建模日期之间的依赖，最后展平并用线性层输出多步预测。

### 2.4 FD-DA-Net 改进模型

开放题将原 CNN-Transformer 替换为 FD-DA-Net（Frequency-Domain Dynamic Attention Network）。该模型包含三类特征源：时域 LSTM 分支提取局部连续变化，频域 FFT 分支提取周期和全局趋势，频域自注意力分支在频域中对 Q/K/V 做逐元素交互，再通过 IFFT 回到时域。最后使用轻量级门控网络对三路特征进行 softmax 加权融合，使模型可根据输入样本在局部时序、全局周期和频域增强之间自适应分配权重。该结构保留长序列建模能力，同时把注意力核心计算放在 FFT 域中，目标是降低传统时域注意力的二次复杂度压力。

## 3. 结果与分析

本次实验将每轮训练上限从原来的 6 epoch 改为 {epochs} epoch，并启用 early stopping：验证集损失连续 {config['earlyStopping']['patience']} 个 epoch 未改善时停止，恢复验证集最优权重。每个模型、每个预测长度均使用 5 个随机种子 `{config['seeds']}` 独立训练；最大训练预算为 `3 × 2 × 5 × {epochs} = {total_epochs}` epoch，实际训练轮数由早停决定。评价指标为课程要求的 MSE 与 MAE，并报告 mean±std。本文未新增 RMSE_kWh / MAE_kWh 等辅助指标，以下表格均为强制指标 MSE/MAE。

{table}

{best_notes}

预测曲线和指标对比如下：

![90天预测对比](figures/comparison_h90.png)

![365天预测对比](figures/comparison_h365.png)

![MSE指标对比](figures/metrics_mse.png)

从结果可以观察到，长期预测通常更难维持日级波动与季节趋势，因此 365 天任务对模型稳定性要求更高。LSTM 将历史窗口压缩为隐状态，输出通常更平滑；Transformer 可直接建模输入窗口内任意日期关系，但在小样本日级数据上对初始化更敏感；FD-DA-Net 通过时域、频域和频域注意力三路融合引入周期性归纳偏置，结构上更适合同时处理局部连续性、长期周期和突发波动。

## 4. 讨论

本实验主要难点包括：分钟级缺失值和日级聚合会影响指标尺度；日级样本总量为 {preprocess['dailyRows']} 天，深度模型容易出现过拟合或训练不稳定；天气数据为月度频率，对每日用电变化的解释能力有限。后续可以加入节假日特征、更高频天气变量、学习率调度、多尺度窗口，或尝试 Informer、Autoformer 等长序列预测结构。

## 参考文献

[1] UCI Machine Learning Repository. Individual Household Electric Power Consumption. https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

[2] Météo-France / data.gouv.fr. Données climatologiques de base mensuelles. https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-mensuelles

[3] Hochreiter, S., & Schmidhuber, J. Long Short-Term Memory. Neural Computation, 1997.

[4] Vaswani, A., et al. Attention Is All You Need. NeurIPS, 2017.

[5] Bai, S., Kolter, J. Z., & Koltun, V. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv, 2018.
"""


def markdown_to_html(markdown: str) -> str:
    lines = markdown.splitlines()
    output = []
    in_code = False
    in_table = False
    table_row = 0
    for line in lines:
        if line.startswith("```"):
            output.append("<pre><code>" if not in_code else "</code></pre>")
            in_code = not in_code
            continue
        if in_code:
            output.append(html.escape(line))
            continue
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.split("|")[1:-1]]
            if all(set(cell) <= {"-", ":"} for cell in cells):
                continue
            if not in_table:
                output.append("<table>")
                in_table = True
                table_row = 0
            tag = "th" if table_row == 0 else "td"
            output.append("<tr>" + "".join(f"<{tag}>{html.escape(cell)}</{tag}>" for cell in cells) + "</tr>")
            table_row += 1
            continue
        if in_table:
            output.append("</table>")
            in_table = False
        if line.startswith("# "):
            output.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            output.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("### "):
            output.append(f"<h3>{html.escape(line[4:])}</h3>")
        elif line.startswith("!["):
            alt, src = line[2:].split("](", 1)
            output.append(f'<figure><img src="{html.escape(src[:-1])}" alt="{html.escape(alt)}"><figcaption>{html.escape(alt)}</figcaption></figure>')
        elif line.strip():
            escaped = html.escape(line)
            escaped = escaped.replace("`", "")
            output.append(f"<p>{escaped}</p>")
        else:
            output.append("")
    if in_table:
        output.append("</table>")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>家庭电力消耗预测实验报告</title>
  <style>
    body {{ font-family: "Microsoft YaHei", "Noto Sans CJK SC", Arial, sans-serif; line-height: 1.65; max-width: 980px; margin: 36px auto; color: #111827; }}
    h1, h2, h3 {{ line-height: 1.25; }}
    table {{ border-collapse: collapse; width: 100%; margin: 16px 0 22px; }}
    th, td {{ border: 1px solid #d1d5db; padding: 8px 10px; text-align: left; }}
    th {{ background: #f3f4f6; }}
    code, pre {{ background: #f9fafb; }}
    pre {{ border: 1px solid #e5e7eb; padding: 12px; overflow-x: auto; }}
    img {{ max-width: 100%; border: 1px solid #e5e7eb; }}
    figure {{ margin: 22px 0; page-break-inside: avoid; }}
    figcaption {{ color: #4b5563; font-size: 14px; margin-top: 6px; }}
  </style>
</head>
<body>
{chr(10).join(output)}
</body>
</html>
"""


def wrap_text(draw: ImageDraw.ImageDraw, text: str, size: int, bold: bool, max_width: int) -> List[str]:
    lines = []
    for paragraph in text.split("\n"):
        if not paragraph:
            lines.append("")
            continue
        current = ""
        for char in paragraph:
            candidate = current + char
            if text_width(draw, candidate, size, bold) <= max_width or not current:
                current = candidate
            else:
                lines.append(current)
                current = char
        if current:
            lines.append(current)
    return lines


def draw_paragraph(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    size: int,
    max_width: int,
    line_height: int,
    bold: bool = False,
) -> int:
    x, y = xy
    for line in wrap_text(draw, text, size, bold, max_width):
        draw_text(draw, (x, y), line, size, bold)
        y += line_height
    return y


def generate_pdf(rows: Sequence[Dict[str, str]]) -> None:
    page_size = (1240, 1754)
    margin = 76
    content_width = page_size[0] - margin * 2
    pages = []
    page = Image.new("RGB", page_size, "white")
    draw = ImageDraw.Draw(page)
    y = margin

    def new_page() -> None:
        nonlocal page, draw, y
        pages.append(page)
        page = Image.new("RGB", page_size, "white")
        draw = ImageDraw.Draw(page)
        y = margin

    def ensure_space(height: int) -> None:
        if y + height > page_size[1] - margin:
            new_page()

    def add_heading(text: str, level: int = 1) -> None:
        nonlocal y
        size = 32 if level == 1 else 25 if level == 2 else 21
        spacing_before = 26 if level == 2 else 16 if level == 3 else 0
        ensure_space(spacing_before + size + 28)
        y += spacing_before
        draw_text(draw, (margin, y), text, size, True)
        y += size + 22

    def add_paragraph(text: str, size: int = 18, spacing_after: int = 14, indent: int = 0) -> None:
        nonlocal y
        lines = wrap_text(draw, text, size, False, content_width - indent)
        ensure_space(len(lines) * 30 + spacing_after)
        for line in lines:
            draw_text(draw, (margin + indent, y), line, size)
            y += 30
        y += spacing_after

    def add_code(text: str) -> None:
        nonlocal y
        lines = text.splitlines()
        box_height = len(lines) * 28 + 26
        ensure_space(box_height + 16)
        draw.rectangle([margin, y, page_size[0] - margin, y + box_height], fill="#f9fafb", outline="#e5e7eb")
        yy = y + 13
        for line in lines:
            draw_text(draw, (margin + 18, yy), line, 16)
            yy += 28
        y += box_height + 16

    def add_metrics_table() -> None:
        nonlocal y
        widths = [170, 100, 90, 360, 360]
        row_h = 42
        table_h = row_h * (len(rows) + 1)
        ensure_space(table_h + 22)
        headers = ["模型", "预测长度", "实验轮数", "MSE mean±std", "MAE mean±std"]
        x = margin
        for header, width in zip(headers, widths):
            draw.rectangle([x, y, x + width, y + row_h], fill="#f3f4f6", outline="#9ca3af")
            draw_text(draw, (x + 8, y + 11), header, 15, True)
            x += width
        y += row_h
        for row in rows:
            x = margin
            values = [
                MODEL_LABELS[row["model"]],
                f"{row['horizon']}天",
                row["runs"],
                f"{format_number(float(row['mse_mean']))} ± {format_number(float(row['mse_std']))}",
                f"{format_number(float(row['mae_mean']))} ± {format_number(float(row['mae_std']))}",
            ]
            for value, width in zip(values, widths):
                draw.rectangle([x, y, x + width, y + row_h], outline="#d1d5db")
                draw_text(draw, (x + 8, y + 11), value, 15)
                x += width
            y += row_h
        y += 22

    def add_figure(image_name: str, caption: str) -> None:
        nonlocal y
        figure = Image.open(project_path("results", "figures", image_name)).convert("RGB")
        max_w = content_width
        max_h = 610
        ratio = min(max_w / figure.width, max_h / figure.height)
        figure = figure.resize((int(figure.width * ratio), int(figure.height * ratio)))
        ensure_space(figure.height + 70)
        x = margin + (content_width - figure.width) // 2
        page.paste(figure, (x, y))
        y += figure.height + 8
        caption_w = text_width(draw, caption, 16)
        draw_text(draw, (margin + (content_width - caption_w) / 2, y), caption, 16)
        y += 42

    draw_text(draw, (margin, y), "家庭电力消耗多变量时间序列预测实验报告", 34, True)
    y += 64
    env_info = read_json(project_path("results", "environment.json"))
    config = read_json(project_path("config", "project_config.json"))
    preprocess = read_json(project_path("data", "processed", "preprocess_summary.json"))

    add_paragraph("学生姓名、学号、贡献说明请在提交前填写。本文实验代码与数据处理流程均由脚本自动复现；报告文字使用 AI 辅助整理，并保留必要参考文献。", 17)

    add_heading("1. 问题介绍", 2)
    add_paragraph(
        "本项目使用 UCI Machine Learning Repository 的 Individual Household Electric Power Consumption 数据集，并融合 Météo-France 月度天气数据，对法国一户家庭的日级总有功功率进行多变量时间序列预测。预测目标为未来每日 global_active_power 曲线。按照课程要求，输入为过去 90 天的多变量序列，分别预测未来 90 天和 365 天；两个预测长度分别训练，参数不共用。"
    )
    add_paragraph(
        f"本次重跑采用 Linux + NVIDIA A100 GPU + Python/PyTorch 环境。环境记录为：Python {env_info['python']}，PyTorch {env_info['pytorch']}，CUDA {env_info['torch_cuda']}，GPU {env_info['gpu_name']}。"
    )

    add_heading("2. 模型", 2)
    add_heading("2.1 数据预处理", 3)
    add_paragraph(
        f"原始电力数据粒度为 1 分钟，时间范围为 {preprocess['dateStart']} 至 {preprocess['dateEnd']}。预处理时将分钟级数据聚合为日级数据：global_active_power、global_reactive_power、sub_metering_1、sub_metering_2、sub_metering_3 按天求和，voltage 与 global_intensity 按天求均值，并构造："
    )
    add_code(
        "sub_metering_remainder = global_active_power * 1000 / 60\n"
        "                         - sub_metering_1 - sub_metering_2 - sub_metering_3"
    )
    add_paragraph(
        f"天气数据选用 {config['weatherStation']['name']} 站，提取 RR、NBJRR1、NBJRR5、NBJRR10、NBJBROU。其中 RR 按作业说明除以 10。月度气象变量扩展到对应月份的每日样本，同时加入月份、星期、年内日和周末等周期性特征。"
    )
    add_paragraph(
        f"样本构造沿用原项目：input_window = {config['inputWindow']}，horizons = {config['horizons']}，按时间顺序划分 train/test，并从训练样本尾部切出验证集。输入特征和目标值采用 MinMaxScaler(feature_range=(0, 1)) 等价公式缩放，min/max 只在训练样本拟合；验证集和测试集只使用训练阶段得到的 min/max 变换，不重新拟合且不裁剪，避免测试集泄漏。"
    )

    add_heading("2.2 LSTM", 3)
    add_paragraph("LSTM 模型使用单层 LSTM 编码 90 × 20 的输入序列，再通过线性层直接输出未来 90 天或 365 天预测向量。该模型作为循环神经网络基线，考察门控记忆机制对用电序列的拟合能力。")

    add_heading("2.3 Transformer", 3)
    add_paragraph("Transformer 模型采用 Encoder-only 结构。输入特征先投影到 d_model=16 的隐藏空间并加入正余弦位置编码，然后通过单层自注意力 Encoder 和前馈网络建模日期之间的依赖，最后展平并用线性层输出多步预测。")

    add_heading("2.4 FD-DA-Net 改进模型", 3)
    add_paragraph("开放题将原 CNN-Transformer 替换为 FD-DA-Net（Frequency-Domain Dynamic Attention Network）。该模型包含三类特征源：时域 LSTM 分支提取局部连续变化，频域 FFT 分支提取周期和全局趋势，频域自注意力分支在频域中对 Q/K/V 做逐元素交互，再通过 IFFT 回到时域。最后使用轻量级门控网络对三路特征进行 softmax 加权融合，使模型可根据输入样本在局部时序、全局周期和频域增强之间自适应分配权重。该结构保留长序列建模能力，同时把注意力核心计算放在 FFT 域中，目标是降低传统时域注意力的二次复杂度压力。")

    add_heading("3. 结果与分析", 2)
    add_paragraph(
        f"本次实验将每轮训练上限从原来的 6 epoch 改为 100 epoch，并启用 early stopping：验证集损失连续 {config['earlyStopping']['patience']} 个 epoch 未改善时停止，恢复验证集最优权重。每个模型、每个预测长度均使用 5 个随机种子 {config['seeds']} 独立训练；最大训练预算为 3 × 2 × 5 × 100 = 3000 epoch，实际训练轮数由早停决定。评价指标为课程要求的 MSE 与 MAE，并报告 mean±std。本文未新增 RMSE_kWh / MAE_kWh 等辅助指标，以下表格均为强制指标 MSE/MAE。"
    )
    add_metrics_table()
    for row in best_by_horizon(rows):
        add_paragraph(
            f"在 {row['horizon']} 天预测任务中，按平均 MSE 计算表现最好的方法为 {MODEL_LABELS[row['model']]}，平均 MSE 为 {format_number(float(row['mse_mean']))}，平均 MAE 为 {format_number(float(row['mae_mean']))}。"
        )

    add_figure("comparison_h90.png", "图 1：90 天预测曲线对比")
    add_figure("comparison_h365.png", "图 2：365 天预测曲线对比")
    add_figure("metrics_mse.png", "图 3：MSE 指标对比")
    add_paragraph(
        "从结果可以观察到，长期预测通常更难维持日级波动与季节趋势，因此 365 天任务对模型稳定性要求更高。LSTM 将历史窗口压缩为隐状态，输出通常更平滑；Transformer 可直接建模输入窗口内任意日期关系，但在小样本日级数据上对初始化更敏感；FD-DA-Net 通过时域、频域和频域注意力三路融合引入周期性归纳偏置，结构上更适合同时处理局部连续性、长期周期和突发波动。"
    )

    add_heading("4. 讨论", 2)
    add_paragraph(
        f"本实验主要难点包括：分钟级缺失值和日级聚合会影响指标尺度；日级样本总量为 {preprocess['dailyRows']} 天，深度模型容易出现过拟合或训练不稳定；天气数据为月度频率，对每日用电变化的解释能力有限。后续可以加入节假日特征、更高频天气变量、学习率调度、多尺度窗口，或尝试 Informer、Autoformer 等长序列预测结构。"
    )

    add_heading("参考文献", 2)
    references = [
        "[1] UCI Machine Learning Repository. Individual Household Electric Power Consumption. https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption",
        "[2] Météo-France / data.gouv.fr. Données climatologiques de base mensuelles. https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-mensuelles",
        "[3] Hochreiter, S., & Schmidhuber, J. Long Short-Term Memory. Neural Computation, 1997.",
        "[4] Vaswani, A., et al. Attention Is All You Need. NeurIPS, 2017.",
        "[5] Bai, S., Kolter, J. Z., & Koltun, V. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv, 2018.",
    ]
    for reference in references:
        add_paragraph(reference, 16, spacing_after=8)

    pages.append(page)

    pages[0].save(project_path("reports", "report.pdf"), save_all=True, append_images=pages[1:])


def generate_docx_with_pandoc() -> None:
    command = [
        "pandoc",
        str(project_path("reports", "report.md")),
        "--resource-path",
        str(project_path("reports")),
        "-o",
        str(project_path("reports", "report.docx")),
    ]
    subprocess.run(command, check=True)


def main() -> None:
    project_path("reports").mkdir(parents=True, exist_ok=True)
    copy_report_figures()
    markdown = generate_markdown()
    project_path("reports", "report.md").write_text(markdown, encoding="utf-8")
    project_path("reports", "report.html").write_text(markdown_to_html(markdown), encoding="utf-8")
    rows = ordered_summary_rows()
    generate_pdf(rows)
    generate_docx_with_pandoc()
    print("Wrote reports/report.md, reports/report.html, reports/report.pdf, and reports/report.docx")


if __name__ == "__main__":
    main()

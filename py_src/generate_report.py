from __future__ import annotations

import csv
import html
import json
import math
import shutil
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Sequence

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as PdfImage
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
REPORT_FIGURES_DIR = REPORT_DIR / "figures"
TRADITIONAL_DIR = ROOT / "results" / "traditional_self_attention"

MODEL_ORDER = {"lstm": 0, "transformer": 1, "fd_da_net": 2}
MODEL_LABELS = {
    "lstm": "LSTM",
    "transformer": "Transformer",
    "fd_da_net": "FD-DA-Net (traditional self-attention)",
}
SHORT_MODEL_LABELS = {
    "lstm": "LSTM",
    "transformer": "Transformer",
    "fd_da_net": "FD-DA-Net",
}


def read_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def fmt_metric(row: Dict[str, str], metric: str, digits: int = 3) -> str:
    return f"{fmt(float(row[f'{metric}_mean']), digits)} ± {fmt(float(row[f'{metric}_std']), digits)}"


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[index : index + 2], 16) for index in (0, 2, 4))


def sorted_metric_rows() -> List[Dict[str, str]]:
    base_rows = [
        row
        for row in read_csv(ROOT / "results" / "metrics_summary.csv")
        if row["model"] in {"lstm", "transformer"}
    ]
    final_rows = read_csv(TRADITIONAL_DIR / "metrics_summary.csv")
    rows = base_rows + final_rows
    return sorted(rows, key=lambda row: (int(row["horizon"]), MODEL_ORDER[row["model"]]))


def sorted_run_rows() -> List[Dict[str, str]]:
    base_rows = [
        row
        for row in read_csv(ROOT / "results" / "metrics_runs.csv")
        if row["model"] in {"lstm", "transformer"}
    ]
    final_rows = read_csv(TRADITIONAL_DIR / "metrics_runs.csv")
    rows = base_rows + final_rows
    return sorted(rows, key=lambda row: (int(row["horizon"]), MODEL_ORDER[row["model"]], int(row["seed"])))


def best_by_horizon(rows: Sequence[Dict[str, str]]) -> Dict[int, Dict[str, str]]:
    best: Dict[int, Dict[str, str]] = {}
    for horizon in {int(row["horizon"]) for row in rows}:
        subset = [row for row in rows if int(row["horizon"]) == horizon]
        best[horizon] = min(subset, key=lambda row: float(row["mse_mean"]))
    return best


def training_summary(rows: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    summary: List[Dict[str, str]] = []
    for horizon in sorted({int(row["horizon"]) for row in rows}):
        for model in ["lstm", "transformer", "fd_da_net"]:
            subset = [row for row in rows if int(row["horizon"]) == horizon and row["model"] == model]
            trained = [int(row["epochs_trained"]) for row in subset]
            best_epochs = [int(row["best_epoch"]) for row in subset]
            summary.append(
                {
                    "model": model,
                    "horizon": str(horizon),
                    "epochs_trained": f"{min(trained)}-{max(trained)}",
                    "epochs_mean": fmt(mean(trained), 1),
                    "best_epoch_mean": fmt(mean(best_epochs), 1),
                    "early_stopped": "yes" if all(row["early_stopped"] == "True" for row in subset) else "mixed",
                }
            )
    return summary


def load_pil_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def draw_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    size: int,
    *,
    bold: bool = False,
    fill: str = "#111827",
    anchor: str | None = None,
) -> None:
    draw.text(xy, text, font=load_pil_font(size, bold), fill=fill, anchor=anchor)


def create_metric_chart(rows: Sequence[Dict[str, str]], metric: str, out_path: Path) -> None:
    width, height = 1280, 720
    margin_left, margin_right = 112, 54
    margin_top, margin_bottom = 90, 120
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    horizons = [90, 365]
    models = ["lstm", "transformer", "fd_da_net"]
    colors = {"lstm": "#2E74B5", "transformer": "#7A5A00", "fd_da_net": "#009B72"}
    values = {
        (int(row["horizon"]), row["model"]): (
            float(row[f"{metric}_mean"]),
            float(row[f"{metric}_std"]),
        )
        for row in rows
    }
    max_y = max(mean_value + std_value for mean_value, std_value in values.values()) * 1.16

    def y_pos(value: float) -> int:
        return int(margin_top + plot_h - (value / max_y) * plot_h)

    title = "Final comparison: " + ("MSE" if metric == "mse" else "MAE")
    draw_text(draw, (margin_left, 34), title, 30, bold=True)
    draw.line((margin_left, margin_top, margin_left, margin_top + plot_h), fill="#374151", width=2)
    draw.line((margin_left, margin_top + plot_h, margin_left + plot_w, margin_top + plot_h), fill="#374151", width=2)

    for tick in range(6):
        value = max_y * tick / 5
        y = y_pos(value)
        draw.line((margin_left, y, margin_left + plot_w, y), fill="#E5E7EB", width=1)
        label = f"{value:,.0f}" if metric == "mse" else f"{value:,.0f}"
        draw_text(draw, (margin_left - 12, y), label, 16, fill="#4B5563", anchor="rm")

    group_w = plot_w / len(horizons)
    bar_w = 62
    gap = 18
    for group_index, horizon in enumerate(horizons):
        center = margin_left + group_w * (group_index + 0.5)
        total_bars_w = len(models) * bar_w + (len(models) - 1) * gap
        start = center - total_bars_w / 2
        for model_index, model in enumerate(models):
            x0 = int(start + model_index * (bar_w + gap))
            x1 = x0 + bar_w
            value, std_value = values[(horizon, model)]
            y0 = y_pos(value)
            y1 = margin_top + plot_h
            draw.rectangle((x0, y0, x1, y1), fill=colors[model])
            error_top = y_pos(value + std_value)
            error_bottom = y_pos(max(value - std_value, 0))
            x_mid = (x0 + x1) // 2
            draw.line((x_mid, error_top, x_mid, error_bottom), fill="#111827", width=2)
            draw.line((x_mid - 14, error_top, x_mid + 14, error_top), fill="#111827", width=2)
            draw.line((x_mid - 14, error_bottom, x_mid + 14, error_bottom), fill="#111827", width=2)
            label = f"{value:,.0f}" if metric == "mse" else f"{value:,.1f}"
            draw_text(draw, (x_mid, max(error_top - 12, margin_top + 4)), label, 15, fill="#111827", anchor="mm")
        draw_text(draw, (int(center), height - 72), f"{horizon}-day horizon", 20, bold=True, anchor="mm")

    legend_x = margin_left
    legend_y = height - 38
    for model in models:
        draw.rectangle((legend_x, legend_y - 11, legend_x + 22, legend_y + 11), fill=colors[model])
        draw_text(draw, (legend_x + 30, legend_y - 13), SHORT_MODEL_LABELS[model], 18)
        legend_x += 210

    image.save(out_path)


def prediction_path(model: str, horizon: int) -> Path:
    if model == "fd_da_net":
        return TRADITIONAL_DIR / "predictions" / f"{model}_h{horizon}_seed7.json"
    return ROOT / "results" / "predictions" / f"{model}_h{horizon}_seed7.json"


def load_prediction(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def create_prediction_comparison_chart(horizon: int, out_path: Path) -> None:
    width, height = 1400, 760
    margin_left, margin_right = 102, 44
    margin_top, margin_bottom = 70, 106
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    models = ["lstm", "transformer", "fd_da_net"]
    colors = {
        "ground_truth": "#111827",
        "lstm": "#2E74B5",
        "transformer": "#9B1C1C",
        "fd_da_net": "#009B72",
    }
    labels = {
        "ground_truth": "Ground Truth",
        "lstm": "LSTM",
        "transformer": "Transformer",
        "fd_da_net": "Traditional SA FD-DA-Net",
    }
    predictions = {model: load_prediction(prediction_path(model, horizon)) for model in models}
    reference = predictions["lstm"]
    ground_truth = [float(value) for value in reference["groundTruth"]]
    dates = reference.get("dates", [])
    sample = reference.get("sample", {})
    for model, item in predictions.items():
        if item.get("dates") != dates or item.get("sample", {}).get("sample_id") != sample.get("sample_id"):
            raise ValueError(f"Prediction sample mismatch for {model} h{horizon}")

    all_values = ground_truth[:]
    for item in predictions.values():
        all_values.extend(float(value) for value in item["prediction"])
    min_y = min(all_values)
    max_y = max(all_values)
    pad = max((max_y - min_y) * 0.08, 1.0)
    min_y -= pad
    max_y += pad

    def point_series(values: Sequence[float]) -> List[tuple[float, float]]:
        points: List[tuple[float, float]] = []
        for index, value in enumerate(values):
            x = margin_left + (index / max(len(values) - 1, 1)) * plot_w
            y = margin_top + (1 - (float(value) - min_y) / (max_y - min_y)) * plot_h
            points.append((x, y))
        return points

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw_text(draw, (margin_left, 24), f"Four-line Forecast Comparison: {horizon}-day Horizon", 27, bold=True)
    subtitle = f"seed 7 test sample {sample.get('sample_id')} | {sample.get('target_start_date')} to {sample.get('target_end_date')}"
    draw_text(draw, (margin_left, 54), subtitle, 16, fill="#4B5563")

    for tick in range(6):
        value = min_y + (max_y - min_y) * tick / 5
        y = margin_top + (1 - (value - min_y) / (max_y - min_y)) * plot_h
        draw.line((margin_left, y, margin_left + plot_w, y), fill="#E5E7EB", width=1)
        draw_text(draw, (margin_left - 12, int(y)), f"{value:.0f}", 15, fill="#4B5563", anchor="rm")

    x_ticks = [0, (horizon - 1) // 4, (horizon - 1) // 2, ((horizon - 1) * 3) // 4, horizon - 1]
    for tick in x_ticks:
        x = margin_left + (tick / max(horizon - 1, 1)) * plot_w
        draw.line((x, margin_top + plot_h, x, margin_top + plot_h + 8), fill="#6B7280", width=1)
        draw_text(draw, (int(x), margin_top + plot_h + 23), f"day {tick + 1}", 15, fill="#4B5563", anchor="mm")

    draw.line((margin_left, margin_top, margin_left, margin_top + plot_h), fill="#374151", width=2)
    draw.line((margin_left, margin_top + plot_h, margin_left + plot_w, margin_top + plot_h), fill="#374151", width=2)

    draw.line(point_series(ground_truth), fill=hex_to_rgb(colors["ground_truth"]), width=4)
    for model in models:
        values = [float(value) for value in predictions[model]["prediction"]]
        draw.line(point_series(values), fill=hex_to_rgb(colors[model]), width=3)

    legend = ["ground_truth", "lstm", "transformer", "fd_da_net"]
    legend_x = margin_left
    legend_y = height - 54
    for key in legend:
        draw.line((legend_x, legend_y, legend_x + 44, legend_y), fill=hex_to_rgb(colors[key]), width=5)
        draw_text(draw, (legend_x + 56, legend_y - 12), labels[key], 18)
        legend_x += 245

    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)


def prepare_report_figures(rows: Sequence[Dict[str, str]]) -> None:
    REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    mapping = {
        "fd_da_net_traditional_attention_h90.png": "traditional_prediction_h90.png",
        "fd_da_net_traditional_attention_h365.png": "traditional_prediction_h365.png",
        "fd_da_net_traditional_attention_mse.png": "traditional_fd_mse.png",
        "fd_da_net_traditional_attention_mse_normalized.png": "traditional_fd_normalized_mse.png",
    }
    for src_name, dest_name in mapping.items():
        shutil.copy2(TRADITIONAL_DIR / "figures" / src_name, REPORT_FIGURES_DIR / dest_name)
    create_prediction_comparison_chart(90, REPORT_FIGURES_DIR / "prediction_comparison_h90.png")
    create_prediction_comparison_chart(365, REPORT_FIGURES_DIR / "prediction_comparison_h365.png")
    create_metric_chart(rows, "mse", REPORT_FIGURES_DIR / "final_metric_comparison_mse.png")
    create_metric_chart(rows, "mae", REPORT_FIGURES_DIR / "final_metric_comparison_mae.png")


def markdown_metric_table(rows: Sequence[Dict[str, str]]) -> str:
    lines = [
        "| Model | Horizon | Runs | MSE mean±std | MAE mean±std | Normalized MSE | Normalized MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {MODEL_LABELS[row['model']]} | {row['horizon']} days | {row['runs']} | "
            f"{fmt_metric(row, 'mse')} | {fmt_metric(row, 'mae')} | "
            f"{fmt_metric(row, 'mse_normalized', 6)} | {fmt_metric(row, 'mae_normalized', 6)} |"
        )
    return "\n".join(lines)


def markdown_training_table(rows: Sequence[Dict[str, str]]) -> str:
    lines = [
        "| Model | Horizon | Trained epochs | Mean trained epochs | Mean best epoch | Early stopping |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {MODEL_LABELS[row['model']]} | {row['horizon']} days | {row['epochs_trained']} | "
            f"{row['epochs_mean']} | {row['best_epoch_mean']} | {row['early_stopped']} |"
        )
    return "\n".join(lines)


def generate_markdown() -> str:
    config = read_json(ROOT / "config" / "project_config.json")
    preprocess = read_json(ROOT / "data" / "processed" / "preprocess_summary.json")
    env_info = read_json(TRADITIONAL_DIR / "environment.json")
    metric_rows = sorted_metric_rows()
    run_rows = sorted_run_rows()
    best_rows = best_by_horizon(metric_rows)
    train_table = markdown_training_table(training_summary(run_rows))
    metric_table = markdown_metric_table(metric_rows)
    epochs = int(config["epochs"]["fd_da_net"])
    total_budget = len(config["horizons"]) * len(config["seeds"]) * 3 * epochs

    return f"""# 家庭电力消耗多变量时间序列预测实验报告

> 学生姓名、学号与课程信息请提交前填写。本文的实验结果来自 `ML/results` 中的可复现实验文件，最终改进模型采用 `results/traditional_self_attention` 版本。

## 摘要

本实验使用 UCI Individual Household Electric Power Consumption 数据集，并融合 Meteo-France 巴黎 Montsouris 站月度气象数据，完成家庭日用电量的多变量时间序列预测。输入窗口为过去 {config['inputWindow']} 天，预测目标分别为未来 90 天和 365 天的 `global_active_power` 日聚合序列。基线模型为 LSTM 与 Transformer，开放题最终模型为 FD-DA-Net 的 traditional self-attention 版本。该模型保留 LSTM 时域分支与 FFT 频谱分支，同时将改进分支替换为标准时域 scaled dot-product self-attention，并用动态门控融合三路特征。实验在 5 个随机种子上报告 MSE、MAE 及归一化辅助指标。结果显示，LSTM 在两个预测长度上取得最低误差；最终 FD-DA-Net 在 90 天任务上优于 Transformer，但在 365 天任务中误差和方差明显增大。

## 1. 问题介绍

家庭用电负荷预测是能源管理、需求响应和智能电网调度中的典型时间序列问题。该任务的难点在于用电序列同时包含日常行为习惯、周内周期、季节趋势和异常尖峰；天气变量又以较低频率影响整体用电水平。作业要求使用真实家庭电力数据构建多变量输入，并分别预测 90 天和 365 天两个不同长度的未来序列。

原始电力数据来自 UCI Machine Learning Repository 的 Individual Household Electric Power Consumption 数据集，分钟级记录时间为 {preprocess['dateStart']} 至 {preprocess['dateEnd']}。预处理后得到 {preprocess['dailyRows']} 条日级样本，特征数量为 {len(preprocess['featureColumns'])}。气象数据来自 Meteo-France / data.gouv.fr 的月度基础气候数据，站点为 {preprocess['weatherStation']['name']} ({preprocess['weatherStation']['numPoste']})。

与该类数据集相关的代表性研究可参考 Gasparin, Lukovic and Alippi (2019) 的 *Deep Learning for Time Series Forecasting: The Electric Load Case*。该论文系统比较了前馈网络、循环网络、序列到序列模型和卷积模型在电力负荷预测中的表现，常用评估指标包括 MAE、RMSE、MAPE 等。本作业按课程要求采用 MSE 和 MAE 作为主要指标，并额外报告归一化尺度下的 MSE/MAE 以辅助判断训练稳定性。需要注意的是，本文表格中的主指标是在项目日聚合目标的原始尺度上计算，不能与其他论文中按 kWh、标准化数据或不同预测粒度得到的低于 1 的误差直接比较。

## 2. 模型与实验方法

### 2.1 数据预处理

分钟级电力数据先按日期聚合：`global_active_power`、`global_reactive_power` 和三个 sub-metering 变量按天求和，`voltage` 与 `global_intensity` 按天求平均，并构造未被三个子电表解释的剩余用电量：

```text
sub_metering_remainder = global_active_power * 1000 / 60
                         - sub_metering_1 - sub_metering_2 - sub_metering_3
```

气象变量选取 `RR`、`NBJRR1`、`NBJRR5`、`NBJRR10`、`NBJBROU`，其中 `RR` 按作业说明除以 10。月度气象值扩展到同月每日样本，并加入月份、星期、年内日和周末标记等周期性特征。样本按时间顺序划分训练集、验证集和测试集；`MinMaxScaler(feature_range=(0, 1))` 只在训练集拟合，验证集和测试集使用训练集得到的 min/max 进行转换，避免测试信息泄露。

### 2.2 LSTM 基线

LSTM 使用单层循环结构编码 `90 × {len(preprocess['featureColumns'])}` 的多变量输入窗口，再用线性层直接输出 90 或 365 个未来时间步。它提供了一个参数量较小、对局部连续性建模较强的循环神经网络基线。

### 2.3 Transformer 基线

Transformer 使用 encoder-only 结构。输入特征先投影到 `d_model={config['modelSize']['dModel']}` 的隐藏空间并加入正弦位置编码，然后通过自注意力 encoder 建模输入窗口内任意日期之间的依赖，最后展平并由线性层输出多步预测。

### 2.4 最终改进模型：Traditional Self-Attention FD-DA-Net

最终提交版本位于 `results/traditional_self_attention`。该版本不是旧的频域注意力实现，而是将改进模型中的注意力分支替换为传统时域 scaled dot-product self-attention：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d))V
```

完整结构包含三路分支。第一路为 LSTM 时域分支，用于抽取连续日期之间的局部动态；第二路为 FFT 频谱分支，对投影后的序列执行 `rfft`，经可学习复数频谱滤波后再 `irfft` 回时域，用于增强周期与全局趋势；第三路为传统 self-attention 分支，在 LSTM 隐状态上计算 Q/K/V，并通过标准注意力汇聚全窗口依赖。最后，模型根据输入窗口的均值和末端状态生成三维 softmax 门控权重，对时域、频谱和注意力分支加权融合，再经线性层直接输出多步预测。

### 2.5 训练设置

本次最终实验在 Linux + NVIDIA A100 环境完成：Python {env_info['python']}，PyTorch {env_info['pytorch']}，CUDA {env_info['torch_cuda']}，GPU 为 {env_info['gpu_name']}。批大小为 {config['batchSize']}，FD-DA-Net 学习率为 {config['learningRate']['fd_da_net']}。每个模型、每个预测长度使用随机种子 `{config['seeds']}` 独立训练 5 次。每次训练上限为 {epochs} epoch，并启用 early stopping：验证集损失连续 {config['earlyStopping']['patience']} 个 epoch 未达到至少 {config['earlyStopping']['minDelta']} 的改进时停止并恢复最佳验证权重。三模型、两种预测长度、五个种子的最大训练预算为 `3 × 2 × 5 × {epochs} = {total_budget}` epoch，实际训练轮数由早停决定。

{train_table}

## 3. 结果与分析

下表汇总了 LSTM、Transformer 和最终 FD-DA-Net 版本在 90 天与 365 天任务上的平均结果。MSE/MAE 为课程主指标，Normalized MSE/MAE 为归一化尺度上的辅助指标。

{metric_table}

按平均 MSE 判断，90 天任务的最优模型为 {MODEL_LABELS[best_rows[90]['model']]}，MSE 为 {fmt(float(best_rows[90]['mse_mean']))}，MAE 为 {fmt(float(best_rows[90]['mae_mean']))}；365 天任务的最优模型为 {MODEL_LABELS[best_rows[365]['model']]}，MSE 为 {fmt(float(best_rows[365]['mse_mean']))}，MAE 为 {fmt(float(best_rows[365]['mae_mean']))}。

![90-day four-line prediction comparison](figures/prediction_comparison_h90.png)

![365-day four-line prediction comparison](figures/prediction_comparison_h365.png)

![Final MSE comparison](figures/final_metric_comparison_mse.png)

![Final MAE comparison](figures/final_metric_comparison_mae.png)

结果体现出三个现象。第一，LSTM 在两个预测长度上都保持最低误差，说明在样本量较小、日聚合序列较短的条件下，较简单的循环结构仍然具有强基线价值。第二，最终 FD-DA-Net 在 90 天任务上相对 Transformer 略有优势，MSE 从 Transformer 的 {fmt(float([r for r in metric_rows if r['model'] == 'transformer' and r['horizon'] == '90'][0]['mse_mean']))} 降至 {fmt(float([r for r in metric_rows if r['model'] == 'fd_da_net' and r['horizon'] == '90'][0]['mse_mean']))}，说明 FFT 分支和动态融合对中期预测有一定帮助。第三，365 天任务中 FD-DA-Net 的均值误差和标准差都明显升高，尤其 MSE std 达到 {fmt(float([r for r in metric_rows if r['model'] == 'fd_da_net' and r['horizon'] == '365'][0]['mse_std']))}，表明模型对随机初始化和长期外推更敏感。

预测曲线也支持上述结论。90 天样例中，最终模型能跟随一部分中期波动，但对末段接近零的异常低谷以及之后的快速高峰反应不足。365 天样例中，模型能够学习年内整体趋势和部分高频波动，但对极端尖峰、低谷和长距离状态转换仍存在滞后或幅值偏差。这类误差会在原始日聚合尺度上显著放大 MSE。

## 4. 讨论

本实验的关键经验是：更复杂的注意力或频域结构并不必然优于简单基线。当前数据只有 {preprocess['dailyRows']} 条日级记录，训练样本数量有限；365 天直接多步输出又要求模型同时预测长期趋势和全年逐日波动，因此高容量模型容易在不同随机种子下表现不稳定。相比之下，LSTM 的参数规模更小，归纳偏置更贴近日级负荷的连续变化，因而在本设置中取得了更稳健的结果。

最终 FD-DA-Net 的优点在于结构上显式区分了时域连续性、频谱周期性和窗口内全局依赖，并通过门控动态融合三类信息；它在 90 天任务上确实优于 Transformer。局限在于门控和三分支结构增加了优化难度，长期预测中可能放大误差累积和异常点偏差。后续可尝试加入节假日特征、更高频的天气数据、学习率调度、多尺度输入窗口，或将直接 365 步输出改为分块/递归预测结构。同时，可对门控权重做可视化，分析模型在不同季节和异常用电阶段依赖哪一路分支。

## 参考文献

[1] UCI Machine Learning Repository. Individual Household Electric Power Consumption. https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

[2] Meteo-France / data.gouv.fr. Donnees climatologiques de base mensuelles. https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-mensuelles

[3] Gasparin, A., Lukovic, S., & Alippi, C. Deep Learning for Time Series Forecasting: The Electric Load Case. arXiv:1907.09207, 2019. https://arxiv.org/abs/1907.09207

[4] Hochreiter, S., & Schmidhuber, J. Long Short-Term Memory. Neural Computation, 1997.

[5] Vaswani, A., Shazeer, N., Parmar, N., et al. Attention Is All You Need. NeurIPS, 2017.

## AI 使用说明

本报告使用 AI 辅助整理实验结果、组织文字和生成文档格式；实验数据、指标表格、训练轮数和图像均来自项目文件夹中的实际输出。提交前请补充个人身份信息，并按课程要求确认是否需要删除或调整本说明。
"""


def markdown_to_html(markdown: str) -> str:
    lines = markdown.splitlines()
    output: List[str] = []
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
            output.append(
                f'<figure><img src="{html.escape(src[:-1])}" alt="{html.escape(alt)}">'
                f"<figcaption>{html.escape(alt)}</figcaption></figure>"
            )
        elif line.strip():
            text = html.escape(line).replace("`", "<code>", 1)
            if text.count("<code>") == 1 and "`" in text:
                text = text.replace("`", "</code>", 1)
            output.append(f"<p>{text}</p>")
        else:
            output.append("")
    if in_table:
        output.append("</table>")

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>家庭电力消耗多变量时间序列预测实验报告</title>
  <style>
    body {{ font-family: "Microsoft YaHei", Arial, sans-serif; line-height: 1.65; max-width: 980px; margin: 36px auto; color: #111827; }}
    h1, h2, h3 {{ line-height: 1.25; color: #0B2545; }}
    h1 {{ font-size: 30px; margin-bottom: 20px; }}
    h2 {{ margin-top: 34px; border-bottom: 1px solid #D1D5DB; padding-bottom: 6px; }}
    h3 {{ margin-top: 22px; color: #1F4D78; }}
    table {{ border-collapse: collapse; width: 100%; margin: 16px 0 22px; font-size: 14px; }}
    th, td {{ border: 1px solid #D1D5DB; padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #F2F4F7; }}
    code, pre {{ background: #F9FAFB; }}
    pre {{ border: 1px solid #E5E7EB; padding: 12px; overflow-x: auto; }}
    img {{ max-width: 100%; border: 1px solid #E5E7EB; }}
    figure {{ margin: 22px 0; page-break-inside: avoid; }}
    figcaption {{ color: #4B5563; font-size: 14px; margin-top: 6px; }}
    blockquote {{ color: #4B5563; border-left: 4px solid #D1D5DB; margin-left: 0; padding-left: 14px; }}
  </style>
</head>
<body>
{chr(10).join(output)}
</body>
</html>
"""


def set_run_font(run, *, name: str = "Microsoft YaHei", size: float | None = None, bold: bool | None = None, color: str | None = None) -> None:
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:ascii"), name)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), name)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def style_paragraph(paragraph, *, before: float = 0, after: float = 6, line_spacing: float = 1.1, align=None) -> None:
    paragraph.paragraph_format.space_before = Pt(before)
    paragraph.paragraph_format.space_after = Pt(after)
    paragraph.paragraph_format.line_spacing = line_spacing
    if align is not None:
        paragraph.alignment = align


def add_paragraph(doc: Document, text: str, *, size: float = 10.5, after: float = 6, bold: bool = False, color: str = "111827", align=None):
    paragraph = doc.add_paragraph()
    style_paragraph(paragraph, after=after, align=align)
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=bold, color=color)
    return paragraph


def add_heading(doc: Document, text: str, level: int) -> None:
    paragraph = doc.add_paragraph()
    if level == 1:
        size, color, before, after = 16, "2E74B5", 16, 8
    elif level == 2:
        size, color, before, after = 13, "2E74B5", 12, 6
    else:
        size, color, before, after = 12, "1F4D78", 8, 4
    style_paragraph(paragraph, before=before, after=after, line_spacing=1.1)
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=True, color=color)


def set_cell_margins(cell, top: int = 80, start: int = 120, bottom: int = 80, end: int = 120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin_name, value in {"top": top, "start": start, "bottom": bottom, "end": end}.items():
        node = tc_mar.find(qn(f"w:{margin_name}"))
        if node is None:
            node = OxmlElement(f"w:{margin_name}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_text(cell, text: str, *, bold: bool = False, size: float = 8.5, align=WD_ALIGN_PARAGRAPH.CENTER, fill: str | None = None) -> None:
    cell.text = ""
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    set_cell_margins(cell)
    if fill:
        shade_cell(cell, fill)
    paragraph = cell.paragraphs[0]
    style_paragraph(paragraph, after=0, line_spacing=1.0, align=align)
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=bold, color="111827")


def set_table_geometry(table, widths: Sequence[float]) -> None:
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row in table.rows:
        for index, width in enumerate(widths):
            row.cells[index].width = Inches(width)
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), "9360")
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), "120")
    tbl_ind.set(qn("w:type"), "dxa")


def add_caption(doc: Document, text: str) -> None:
    add_paragraph(doc, text, size=9, after=10, color="4B5563", align=WD_ALIGN_PARAGRAPH.CENTER)


def add_picture(doc: Document, path: Path, caption: str) -> None:
    paragraph = doc.add_paragraph()
    style_paragraph(paragraph, before=8, after=4, line_spacing=1.0, align=WD_ALIGN_PARAGRAPH.CENTER)
    run = paragraph.add_run()
    run.add_picture(str(path), width=Inches(6.2))
    add_caption(doc, caption)


def build_metric_table(doc: Document, rows: Sequence[Dict[str, str]], horizon: int) -> None:
    subset = [row for row in rows if int(row["horizon"]) == horizon]
    add_paragraph(doc, f"表：{horizon} 天预测结果（mean ± std，5 个随机种子）", size=9, after=4, color="4B5563")
    table = doc.add_table(rows=len(subset) + 1, cols=5)
    set_table_geometry(table, [1.45, 1.55, 1.55, 0.95, 1.0])
    headers = ["模型", "MSE", "MAE", "Norm MSE", "Norm MAE"]
    for cell, header in zip(table.rows[0].cells, headers):
        set_cell_text(cell, header, bold=True, fill="F2F4F7")
    for row_index, row in enumerate(subset, start=1):
        values = [
            SHORT_MODEL_LABELS[row["model"]],
            fmt_metric(row, "mse"),
            fmt_metric(row, "mae"),
            fmt_metric(row, "mse_normalized", 5),
            fmt_metric(row, "mae_normalized", 5),
        ]
        for cell, value in zip(table.rows[row_index].cells, values):
            set_cell_text(cell, value, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_paragraph()


def build_training_table(doc: Document, rows: Sequence[Dict[str, str]]) -> None:
    add_paragraph(doc, "表：实际训练轮数汇总（每次训练上限 100 epoch）", size=9, after=4, color="4B5563")
    table = doc.add_table(rows=len(rows) + 1, cols=6)
    set_table_geometry(table, [1.25, 0.75, 1.0, 1.15, 1.05, 1.3])
    headers = ["模型", "长度", "实际 epoch", "平均 epoch", "平均最佳", "早停"]
    for cell, header in zip(table.rows[0].cells, headers):
        set_cell_text(cell, header, bold=True, fill="F2F4F7")
    for row_index, row in enumerate(rows, start=1):
        values = [
            SHORT_MODEL_LABELS[row["model"]],
            f"{row['horizon']} 天",
            row["epochs_trained"],
            row["epochs_mean"],
            row["best_epoch_mean"],
            "全部早停" if row["early_stopped"] == "yes" else "部分早停",
        ]
        for cell, value in zip(table.rows[row_index].cells, values):
            set_cell_text(cell, value)
    doc.add_paragraph()


def configure_docx(doc: Document) -> None:
    section = doc.sections[0]
    section.start_type = WD_SECTION_START.NEW_PAGE
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1

    header = section.header.paragraphs[0]
    style_paragraph(header, after=0, line_spacing=1.0)
    run = header.add_run("Machine Learning Assignment Report | Traditional Self-Attention FD-DA-Net")
    set_run_font(run, size=8.5, color="6B7280")

    footer = section.footer.paragraphs[0]
    style_paragraph(footer, after=0, line_spacing=1.0, align=WD_ALIGN_PARAGRAPH.CENTER)
    run = footer.add_run("家庭电力消耗预测实验报告")
    set_run_font(run, size=8.5, color="6B7280")


def add_title_block(doc: Document, env_info: Dict) -> None:
    add_paragraph(doc, "家庭电力消耗多变量时间序列预测实验报告", size=22, after=4, bold=True, color="0B2545")
    add_paragraph(doc, "最终版本：Traditional Self-Attention FD-DA-Net", size=12.5, after=10, color="374151")
    add_paragraph(doc, "学生姓名 / 学号 / 课程信息：请提交前填写", size=10.5, after=4, color="4B5563")
    add_paragraph(
        doc,
        f"实验环境：Python {env_info['python']}，PyTorch {env_info['pytorch']}，CUDA {env_info['torch_cuda']}，GPU {env_info['gpu_name']}",
        size=10,
        after=12,
        color="4B5563",
    )
    rule = doc.add_paragraph()
    style_paragraph(rule, after=10)
    p_pr = rule._p.get_or_add_pPr()
    border = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "8")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "D1D5DB")
    border.append(bottom)
    p_pr.append(border)


def generate_docx() -> None:
    config = read_json(ROOT / "config" / "project_config.json")
    preprocess = read_json(ROOT / "data" / "processed" / "preprocess_summary.json")
    env_info = read_json(TRADITIONAL_DIR / "environment.json")
    metric_rows = sorted_metric_rows()
    run_rows = sorted_run_rows()
    train_rows = training_summary(run_rows)
    best_rows = best_by_horizon(metric_rows)
    total_budget = len(config["horizons"]) * len(config["seeds"]) * 3 * int(config["epochs"]["fd_da_net"])

    doc = Document()
    configure_docx(doc)
    add_title_block(doc, env_info)

    add_heading(doc, "摘要", 1)
    add_paragraph(
        doc,
        f"本实验使用 UCI Individual Household Electric Power Consumption 数据集，并融合 Meteo-France 巴黎 Montsouris 站月度气象数据，完成家庭日用电量的多变量时间序列预测。输入窗口为过去 {config['inputWindow']} 天，预测目标分别为未来 90 天和 365 天的 global_active_power 日聚合序列。基线模型为 LSTM 与 Transformer，开放题最终模型为 FD-DA-Net 的 traditional self-attention 版本。实验在 5 个随机种子上报告 MSE、MAE 及归一化辅助指标。结果显示，LSTM 在两个预测长度上取得最低误差；最终 FD-DA-Net 在 90 天任务上优于 Transformer，但在 365 天任务中误差和方差明显增大。",
    )

    add_heading(doc, "1. 问题介绍", 1)
    add_paragraph(
        doc,
        f"家庭用电负荷预测是能源管理、需求响应和智能电网调度中的典型时间序列问题。原始电力数据来自 UCI Machine Learning Repository 的 Individual Household Electric Power Consumption 数据集，分钟级记录时间为 {preprocess['dateStart']} 至 {preprocess['dateEnd']}。预处理后得到 {preprocess['dailyRows']} 条日级样本，特征数量为 {len(preprocess['featureColumns'])}。气象数据来自 Meteo-France / data.gouv.fr 的月度基础气候数据，站点为 {preprocess['weatherStation']['name']} ({preprocess['weatherStation']['numPoste']})。",
    )
    add_paragraph(
        doc,
        "相关研究可参考 Gasparin, Lukovic and Alippi (2019) 的 Deep Learning for Time Series Forecasting: The Electric Load Case。该论文比较了多类深度学习结构在电力负荷预测中的表现，常用指标包括 MAE、RMSE、MAPE 等。本作业按课程要求采用 MSE 和 MAE 作为主要指标，并额外报告归一化 MSE/MAE。本文主指标是在项目日聚合目标的原始尺度上计算，不能与其他论文中按 kWh、标准化数据或不同预测粒度得到的低于 1 的误差直接比较。",
    )

    add_heading(doc, "2. 模型与实验方法", 1)
    add_heading(doc, "2.1 数据预处理", 2)
    add_paragraph(
        doc,
        "分钟级电力数据先按日期聚合：global_active_power、global_reactive_power 和三个 sub-metering 变量按天求和，voltage 与 global_intensity 按天求平均，并构造 sub_metering_remainder。月度气象值扩展到同月每日样本，并加入月份、星期、年内日和周末标记等周期性特征。样本按时间顺序划分训练集、验证集和测试集；MinMaxScaler 只在训练集拟合，验证集和测试集使用训练集得到的 min/max 进行转换，避免测试信息泄露。",
    )
    add_heading(doc, "2.2 基线模型", 2)
    add_paragraph(
        doc,
        f"LSTM 使用单层循环结构编码 90 × {len(preprocess['featureColumns'])} 的多变量输入窗口，再用线性层直接输出多步预测。Transformer 使用 encoder-only 结构，输入特征先投影到 d_model={config['modelSize']['dModel']} 的隐藏空间并加入正弦位置编码，然后通过自注意力 encoder 建模输入窗口内任意日期之间的依赖。",
    )
    add_heading(doc, "2.3 最终改进模型", 2)
    add_paragraph(
        doc,
        "最终提交版本位于 results/traditional_self_attention。该版本不是旧的频域注意力实现，而是将改进模型中的注意力分支替换为传统时域 scaled dot-product self-attention。完整结构包含 LSTM 时域分支、FFT 频谱分支和传统 self-attention 分支。模型根据输入窗口的均值和末端状态生成三维 softmax 门控权重，对三路特征动态加权融合，再经线性层直接输出多步预测。",
    )
    add_heading(doc, "2.4 训练设置", 2)
    add_paragraph(
        doc,
        f"本次最终实验在 Linux + NVIDIA A100 环境完成：Python {env_info['python']}，PyTorch {env_info['pytorch']}，CUDA {env_info['torch_cuda']}，GPU 为 {env_info['gpu_name']}。每个模型、每个预测长度使用随机种子 {config['seeds']} 独立训练 5 次。每次训练上限为 {config['epochs']['fd_da_net']} epoch，并启用 early stopping；三模型、两种预测长度、五个种子的最大训练预算为 3 × 2 × 5 × {config['epochs']['fd_da_net']} = {total_budget} epoch。",
    )
    build_training_table(doc, train_rows)

    add_heading(doc, "3. 结果与分析", 1)
    add_paragraph(
        doc,
        "下表汇总 LSTM、Transformer 和最终 FD-DA-Net 版本在 90 天与 365 天任务上的平均结果。MSE/MAE 为课程主指标，Normalized MSE/MAE 为归一化尺度上的辅助指标。",
    )
    build_metric_table(doc, metric_rows, 90)
    build_metric_table(doc, metric_rows, 365)
    add_paragraph(
        doc,
        f"按平均 MSE 判断，90 天任务的最优模型为 {MODEL_LABELS[best_rows[90]['model']]}，MSE 为 {fmt(float(best_rows[90]['mse_mean']))}，MAE 为 {fmt(float(best_rows[90]['mae_mean']))}；365 天任务的最优模型为 {MODEL_LABELS[best_rows[365]['model']]}，MSE 为 {fmt(float(best_rows[365]['mse_mean']))}，MAE 为 {fmt(float(best_rows[365]['mae_mean']))}。",
    )
    add_picture(doc, REPORT_FIGURES_DIR / "prediction_comparison_h90.png", "图 1：90 天任务四线对比：Ground Truth、LSTM、Transformer 与 traditional_self_attention 最终版本。")
    add_picture(doc, REPORT_FIGURES_DIR / "prediction_comparison_h365.png", "图 2：365 天任务四线对比：Ground Truth、LSTM、Transformer 与 traditional_self_attention 最终版本。")
    add_picture(doc, REPORT_FIGURES_DIR / "final_metric_comparison_mse.png", "图 3：三类模型在两个预测长度上的 MSE 对比。")
    add_picture(doc, REPORT_FIGURES_DIR / "final_metric_comparison_mae.png", "图 4：三类模型在两个预测长度上的 MAE 对比。")
    add_paragraph(
        doc,
        "结果显示，LSTM 在两个预测长度上都保持最低误差；最终 FD-DA-Net 在 90 天任务上相对 Transformer 略有优势，说明 FFT 分支和动态融合对中期预测有一定帮助；但在 365 天任务中，FD-DA-Net 的均值误差和标准差明显升高，表明模型对随机初始化和长期外推更敏感。预测曲线中也可以看到，模型能学习整体趋势和部分高频波动，但对极端尖峰、接近零的低谷以及长距离状态转换仍存在滞后或幅值偏差。",
    )

    add_heading(doc, "4. 讨论", 1)
    add_paragraph(
        doc,
        f"本实验的关键经验是：更复杂的注意力或频域结构并不必然优于简单基线。当前数据只有 {preprocess['dailyRows']} 条日级记录，训练样本数量有限；365 天直接多步输出又要求模型同时预测长期趋势和全年逐日波动，因此高容量模型容易在不同随机种子下表现不稳定。相比之下，LSTM 的参数规模更小，归纳偏置更贴近日级负荷的连续变化，因而在本设置中取得了更稳健的结果。",
    )
    add_paragraph(
        doc,
        "最终 FD-DA-Net 的优点在于结构上显式区分了时域连续性、频谱周期性和窗口内全局依赖，并通过门控动态融合三类信息；它在 90 天任务上确实优于 Transformer。局限在于门控和三分支结构增加了优化难度，长期预测中可能放大误差累积和异常点偏差。后续可尝试加入节假日特征、更高频的天气数据、学习率调度、多尺度输入窗口，或将直接 365 步输出改为分块/递归预测结构。",
    )

    add_heading(doc, "参考文献", 1)
    references = [
        "[1] UCI Machine Learning Repository. Individual Household Electric Power Consumption. https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption",
        "[2] Meteo-France / data.gouv.fr. Donnees climatologiques de base mensuelles. https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-mensuelles",
        "[3] Gasparin, A., Lukovic, S., & Alippi, C. Deep Learning for Time Series Forecasting: The Electric Load Case. arXiv:1907.09207, 2019. https://arxiv.org/abs/1907.09207",
        "[4] Hochreiter, S., & Schmidhuber, J. Long Short-Term Memory. Neural Computation, 1997.",
        "[5] Vaswani, A., Shazeer, N., Parmar, N., et al. Attention Is All You Need. NeurIPS, 2017.",
    ]
    for reference in references:
        add_paragraph(doc, reference, size=9.5, after=4)

    add_heading(doc, "AI 使用说明", 1)
    add_paragraph(
        doc,
        "本报告使用 AI 辅助整理实验结果、组织文字和生成文档格式；实验数据、指标表格、训练轮数和图像均来自项目文件夹中的实际输出。提交前请补充个人身份信息，并按课程要求确认是否需要删除或调整本说明。",
    )

    doc.save(REPORT_DIR / "report.docx")


def register_pdf_fonts() -> tuple[str, str]:
    regular = "ReportCJK"
    bold = "ReportCJKBold"
    regular_path = Path("C:/Windows/Fonts/NotoSansSC-VF.ttf")
    bold_path = Path("C:/Windows/Fonts/NotoSansSC-VF.ttf")
    if regular not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(regular, str(regular_path)))
    if bold not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(bold, str(bold_path)))
    return regular, bold


def add_pdf_paragraph(story: List, text: str, style: ParagraphStyle) -> None:
    story.append(Paragraph(html.escape(text), style))


def pdf_image(path: Path, max_width: float, max_height: float) -> PdfImage:
    with Image.open(path) as image:
        width, height = image.size
    ratio = min(max_width / width, max_height / height)
    item = PdfImage(str(path), width=width * ratio, height=height * ratio)
    return item


def pdf_metric_table(rows: Sequence[Dict[str, str]], horizon: int, regular_font: str, bold_font: str) -> Table:
    subset = [row for row in rows if int(row["horizon"]) == horizon]
    data = [["模型", "MSE", "MAE", "Norm MSE", "Norm MAE"]]
    for row in subset:
        data.append(
            [
                SHORT_MODEL_LABELS[row["model"]],
                fmt_metric(row, "mse"),
                fmt_metric(row, "mae"),
                fmt_metric(row, "mse_normalized", 5),
                fmt_metric(row, "mae_normalized", 5),
            ]
        )
    table = Table(data, colWidths=[1.25 * inch, 1.55 * inch, 1.55 * inch, 1.05 * inch, 1.1 * inch])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), regular_font),
                ("FONTNAME", (0, 0), (-1, 0), bold_font),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F4F7")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def pdf_training_table(rows: Sequence[Dict[str, str]], regular_font: str, bold_font: str) -> Table:
    data = [["模型", "长度", "实际 epoch", "平均 epoch", "平均最佳", "早停"]]
    for row in rows:
        data.append(
            [
                SHORT_MODEL_LABELS[row["model"]],
                f"{row['horizon']} 天",
                row["epochs_trained"],
                row["epochs_mean"],
                row["best_epoch_mean"],
                "全部早停" if row["early_stopped"] == "yes" else "部分早停",
            ]
        )
    table = Table(data, colWidths=[1.2 * inch, 0.7 * inch, 1.0 * inch, 1.0 * inch, 0.9 * inch, 1.0 * inch])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), regular_font),
                ("FONTNAME", (0, 0), (-1, 0), bold_font),
                ("FONTSIZE", (0, 0), (-1, -1), 8.0),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F4F7")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def generate_pdf() -> None:
    regular_font, bold_font = register_pdf_fonts()
    config = read_json(ROOT / "config" / "project_config.json")
    preprocess = read_json(ROOT / "data" / "processed" / "preprocess_summary.json")
    env_info = read_json(TRADITIONAL_DIR / "environment.json")
    metric_rows = sorted_metric_rows()
    run_rows = sorted_run_rows()
    train_rows = training_summary(run_rows)
    best_rows = best_by_horizon(metric_rows)
    total_budget = len(config["horizons"]) * len(config["seeds"]) * 3 * int(config["epochs"]["fd_da_net"])

    doc = SimpleDocTemplate(
        str(REPORT_DIR / "report.pdf"),
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title="家庭电力消耗多变量时间序列预测实验报告",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            "ReportTitle",
            fontName=bold_font,
            fontSize=21,
            leading=27,
            textColor=colors.HexColor("#0B2545"),
            alignment=TA_LEFT,
            spaceAfter=8,
            wordWrap="CJK",
        )
    )
    styles.add(
        ParagraphStyle(
            "ReportSubtitle",
            fontName=regular_font,
            fontSize=10.5,
            leading=15,
            textColor=colors.HexColor("#4B5563"),
            spaceAfter=8,
            wordWrap="CJK",
        )
    )
    styles.add(
        ParagraphStyle(
            "ReportBody",
            fontName=regular_font,
            fontSize=9.6,
            leading=14.2,
            textColor=colors.HexColor("#111827"),
            spaceAfter=6,
            wordWrap="CJK",
        )
    )
    styles.add(
        ParagraphStyle(
            "ReportH1",
            fontName=bold_font,
            fontSize=15,
            leading=20,
            textColor=colors.HexColor("#2E74B5"),
            spaceBefore=12,
            spaceAfter=7,
            wordWrap="CJK",
        )
    )
    styles.add(
        ParagraphStyle(
            "ReportH2",
            fontName=bold_font,
            fontSize=11.5,
            leading=16,
            textColor=colors.HexColor("#1F4D78"),
            spaceBefore=8,
            spaceAfter=5,
            wordWrap="CJK",
        )
    )
    styles.add(
        ParagraphStyle(
            "ReportCaption",
            fontName=regular_font,
            fontSize=8.4,
            leading=11,
            textColor=colors.HexColor("#4B5563"),
            alignment=TA_CENTER,
            spaceAfter=9,
            wordWrap="CJK",
        )
    )

    story: List = []
    story.append(Paragraph("家庭电力消耗多变量时间序列预测实验报告", styles["ReportTitle"]))
    story.append(Paragraph("最终版本：Traditional Self-Attention FD-DA-Net", styles["ReportSubtitle"]))
    story.append(Paragraph("学生姓名 / 学号 / 课程信息：请提交前填写", styles["ReportSubtitle"]))
    story.append(
        Paragraph(
            html.escape(
                f"实验环境：Python {env_info['python']}，PyTorch {env_info['pytorch']}，CUDA {env_info['torch_cuda']}，GPU {env_info['gpu_name']}"
            ),
            styles["ReportSubtitle"],
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("摘要", styles["ReportH1"]))
    add_pdf_paragraph(
        story,
        f"本实验使用 UCI Individual Household Electric Power Consumption 数据集，并融合 Meteo-France 巴黎 Montsouris 站月度气象数据，完成家庭日用电量的多变量时间序列预测。输入窗口为过去 {config['inputWindow']} 天，预测目标分别为未来 90 天和 365 天的 global_active_power 日聚合序列。基线模型为 LSTM 与 Transformer，开放题最终模型为 FD-DA-Net 的 traditional self-attention 版本。实验在 5 个随机种子上报告 MSE、MAE 及归一化辅助指标。结果显示，LSTM 在两个预测长度上取得最低误差；最终 FD-DA-Net 在 90 天任务上优于 Transformer，但在 365 天任务中误差和方差明显增大。",
        styles["ReportBody"],
    )

    story.append(Paragraph("1. 问题介绍", styles["ReportH1"]))
    add_pdf_paragraph(
        story,
        f"家庭用电负荷预测是能源管理、需求响应和智能电网调度中的典型时间序列问题。原始电力数据来自 UCI Machine Learning Repository 的 Individual Household Electric Power Consumption 数据集，分钟级记录时间为 {preprocess['dateStart']} 至 {preprocess['dateEnd']}。预处理后得到 {preprocess['dailyRows']} 条日级样本，特征数量为 {len(preprocess['featureColumns'])}。气象数据来自 Meteo-France / data.gouv.fr 的月度基础气候数据，站点为 {preprocess['weatherStation']['name']} ({preprocess['weatherStation']['numPoste']})。",
        styles["ReportBody"],
    )
    add_pdf_paragraph(
        story,
        "相关研究可参考 Gasparin, Lukovic and Alippi (2019) 的 Deep Learning for Time Series Forecasting: The Electric Load Case。该论文比较了多类深度学习结构在电力负荷预测中的表现，常用指标包括 MAE、RMSE、MAPE 等。本作业按课程要求采用 MSE 和 MAE 作为主要指标，并额外报告归一化 MSE/MAE。本文主指标是在项目日聚合目标的原始尺度上计算，不能与其他论文中按 kWh、标准化数据或不同预测粒度得到的低于 1 的误差直接比较。",
        styles["ReportBody"],
    )

    story.append(Paragraph("2. 模型与实验方法", styles["ReportH1"]))
    story.append(Paragraph("2.1 数据预处理", styles["ReportH2"]))
    add_pdf_paragraph(
        story,
        "分钟级电力数据先按日期聚合：global_active_power、global_reactive_power 和三个 sub-metering 变量按天求和，voltage 与 global_intensity 按天求平均，并构造 sub_metering_remainder。月度气象值扩展到同月每日样本，并加入月份、星期、年内日和周末标记等周期性特征。样本按时间顺序划分训练集、验证集和测试集；MinMaxScaler 只在训练集拟合，验证集和测试集使用训练集得到的 min/max 进行转换，避免测试信息泄露。",
        styles["ReportBody"],
    )
    story.append(Paragraph("2.2 基线模型", styles["ReportH2"]))
    add_pdf_paragraph(
        story,
        f"LSTM 使用单层循环结构编码 90 × {len(preprocess['featureColumns'])} 的多变量输入窗口，再用线性层直接输出多步预测。Transformer 使用 encoder-only 结构，输入特征先投影到 d_model={config['modelSize']['dModel']} 的隐藏空间并加入正弦位置编码，然后通过自注意力 encoder 建模输入窗口内任意日期之间的依赖。",
        styles["ReportBody"],
    )
    story.append(Paragraph("2.3 最终改进模型", styles["ReportH2"]))
    add_pdf_paragraph(
        story,
        "最终提交版本位于 results/traditional_self_attention。该版本不是旧的频域注意力实现，而是将改进模型中的注意力分支替换为传统时域 scaled dot-product self-attention。完整结构包含 LSTM 时域分支、FFT 频谱分支和传统 self-attention 分支。模型根据输入窗口的均值和末端状态生成三维 softmax 门控权重，对三路特征动态加权融合，再经线性层直接输出多步预测。",
        styles["ReportBody"],
    )
    story.append(Paragraph("2.4 训练设置", styles["ReportH2"]))
    add_pdf_paragraph(
        story,
        f"本次最终实验在 Linux + NVIDIA A100 环境完成：Python {env_info['python']}，PyTorch {env_info['pytorch']}，CUDA {env_info['torch_cuda']}，GPU 为 {env_info['gpu_name']}。每个模型、每个预测长度使用随机种子 {config['seeds']} 独立训练 5 次。每次训练上限为 {config['epochs']['fd_da_net']} epoch，并启用 early stopping；最大训练预算为 3 × 2 × 5 × {config['epochs']['fd_da_net']} = {total_budget} epoch。",
        styles["ReportBody"],
    )
    story.append(Paragraph("表：实际训练轮数汇总（每次训练上限 100 epoch）", styles["ReportCaption"]))
    story.append(pdf_training_table(train_rows, regular_font, bold_font))
    story.append(Spacer(1, 8))

    story.append(Paragraph("3. 结果与分析", styles["ReportH1"]))
    add_pdf_paragraph(
        story,
        "下表汇总 LSTM、Transformer 和最终 FD-DA-Net 版本在 90 天与 365 天任务上的平均结果。MSE/MAE 为课程主指标，Normalized MSE/MAE 为归一化尺度上的辅助指标。",
        styles["ReportBody"],
    )
    story.append(Paragraph("表：90 天预测结果（mean ± std，5 个随机种子）", styles["ReportCaption"]))
    story.append(pdf_metric_table(metric_rows, 90, regular_font, bold_font))
    story.append(Spacer(1, 8))
    story.append(Paragraph("表：365 天预测结果（mean ± std，5 个随机种子）", styles["ReportCaption"]))
    story.append(pdf_metric_table(metric_rows, 365, regular_font, bold_font))
    story.append(Spacer(1, 8))
    add_pdf_paragraph(
        story,
        f"按平均 MSE 判断，90 天任务的最优模型为 {MODEL_LABELS[best_rows[90]['model']]}，MSE 为 {fmt(float(best_rows[90]['mse_mean']))}，MAE 为 {fmt(float(best_rows[90]['mae_mean']))}；365 天任务的最优模型为 {MODEL_LABELS[best_rows[365]['model']]}，MSE 为 {fmt(float(best_rows[365]['mse_mean']))}，MAE 为 {fmt(float(best_rows[365]['mae_mean']))}。",
        styles["ReportBody"],
    )
    figure_specs = [
        ("prediction_comparison_h90.png", "图 1：90 天任务四线对比：Ground Truth、LSTM、Transformer 与 traditional_self_attention 最终版本。", 3.5 * inch),
        ("prediction_comparison_h365.png", "图 2：365 天任务四线对比：Ground Truth、LSTM、Transformer 与 traditional_self_attention 最终版本。", 3.5 * inch),
        ("final_metric_comparison_mse.png", "图 3：三类模型在两个预测长度上的 MSE 对比。", 3.3 * inch),
        ("final_metric_comparison_mae.png", "图 4：三类模型在两个预测长度上的 MAE 对比。", 3.3 * inch),
    ]
    for image_name, caption, max_height in figure_specs:
        story.append(
            KeepTogether(
                [
                    pdf_image(REPORT_FIGURES_DIR / image_name, 6.35 * inch, max_height),
                    Paragraph(caption, styles["ReportCaption"]),
                ]
            )
        )
    add_pdf_paragraph(
        story,
        "结果显示，LSTM 在两个预测长度上都保持最低误差；最终 FD-DA-Net 在 90 天任务上相对 Transformer 略有优势，说明 FFT 分支和动态融合对中期预测有一定帮助；但在 365 天任务中，FD-DA-Net 的均值误差和标准差明显升高，表明模型对随机初始化和长期外推更敏感。预测曲线中也可以看到，模型能学习整体趋势和部分高频波动，但对极端尖峰、接近零的低谷以及长距离状态转换仍存在滞后或幅值偏差。",
        styles["ReportBody"],
    )

    story.append(Paragraph("4. 讨论", styles["ReportH1"]))
    add_pdf_paragraph(
        story,
        f"本实验的关键经验是：更复杂的注意力或频域结构并不必然优于简单基线。当前数据只有 {preprocess['dailyRows']} 条日级记录，训练样本数量有限；365 天直接多步输出又要求模型同时预测长期趋势和全年逐日波动，因此高容量模型容易在不同随机种子下表现不稳定。相比之下，LSTM 的参数规模更小，归纳偏置更贴近日级负荷的连续变化，因而在本设置中取得了更稳健的结果。",
        styles["ReportBody"],
    )
    add_pdf_paragraph(
        story,
        "最终 FD-DA-Net 的优点在于结构上显式区分了时域连续性、频谱周期性和窗口内全局依赖，并通过门控动态融合三类信息；它在 90 天任务上确实优于 Transformer。局限在于门控和三分支结构增加了优化难度，长期预测中可能放大误差累积和异常点偏差。后续可尝试加入节假日特征、更高频的天气数据、学习率调度、多尺度输入窗口，或将直接 365 步输出改为分块/递归预测结构。",
        styles["ReportBody"],
    )
    story.append(Paragraph("参考文献", styles["ReportH1"]))
    for reference in [
        "[1] UCI Machine Learning Repository. Individual Household Electric Power Consumption. https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption",
        "[2] Meteo-France / data.gouv.fr. Donnees climatologiques de base mensuelles. https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-mensuelles",
        "[3] Gasparin, A., Lukovic, S., & Alippi, C. Deep Learning for Time Series Forecasting: The Electric Load Case. arXiv:1907.09207, 2019. https://arxiv.org/abs/1907.09207",
        "[4] Hochreiter, S., & Schmidhuber, J. Long Short-Term Memory. Neural Computation, 1997.",
        "[5] Vaswani, A., Shazeer, N., Parmar, N., et al. Attention Is All You Need. NeurIPS, 2017.",
    ]:
        add_pdf_paragraph(story, reference, styles["ReportBody"])
    story.append(Paragraph("AI 使用说明", styles["ReportH1"]))
    add_pdf_paragraph(
        story,
        "本报告使用 AI 辅助整理实验结果、组织文字和生成文档格式；实验数据、指标表格、训练轮数和图像均来自项目文件夹中的实际输出。提交前请补充个人身份信息，并按课程要求确认是否需要删除或调整本说明。",
        styles["ReportBody"],
    )

    doc.build(story)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    metric_rows = sorted_metric_rows()
    prepare_report_figures(metric_rows)
    markdown = generate_markdown()
    (REPORT_DIR / "report.md").write_text(markdown, encoding="utf-8")
    (REPORT_DIR / "report.html").write_text(markdown_to_html(markdown), encoding="utf-8")
    generate_docx()
    generate_pdf()
    print("Wrote reports/report.md, reports/report.html, reports/report.docx, reports/report.pdf, and report figures.")


if __name__ == "__main__":
    main()

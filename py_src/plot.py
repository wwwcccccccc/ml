from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from .data import project_path, read_csv, read_json


MODEL_LABELS = {
    "lstm": "LSTM",
    "transformer": "Transformer",
    "fd_da_net": "FD-DA-Net",
    "cnn_transformer": "CNN-T",
    "cnn_transformer_freq": "CNN-T+FFT",
    "cnn_transformer_residual": "CNN-T+Res",
    "cnn_transformer_freq_residual": "CNN-T+FFT+Res",
    "tcn_freq_revin": "TCN+RevIN+Freq",
    "lstm_freq_revin": "LSTM+RevIN+Freq",
}
COLORS = {
    "GroundTruth": "#111827",
    "lstm": "#2563eb",
    "transformer": "#dc2626",
    "fd_da_net": "#059669",
    "cnn_transformer": "#059669",
    "cnn_transformer_freq": "#7c3aed",
    "cnn_transformer_residual": "#f59e0b",
    "cnn_transformer_freq_residual": "#0f766e",
    "tcn_freq_revin": "#9333ea",
    "lstm_freq_revin": "#0891b2",
}
ACTIVE_MODELS = ["lstm", "transformer", "fd_da_net"]
LEGACY_MODELS = ["lstm", "transformer", "cnn_transformer"]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf" if bold else "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def hex_to_rgb(value: str) -> Tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[idx : idx + 2], 16) for idx in (0, 2, 4))


def format_number(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def points_for(
    values: Sequence[float],
    min_y: float,
    max_y: float,
    width: int,
    height: int,
    margin: Dict[str, int],
) -> List[Tuple[float, float]]:
    plot_w = width - margin["left"] - margin["right"]
    plot_h = height - margin["top"] - margin["bottom"]
    denom = max(max_y - min_y, 1e-8)
    points = []
    for idx, value in enumerate(values):
        x = margin["left"] + (idx / max(len(values) - 1, 1)) * plot_w
        y = margin["top"] + (1 - (float(value) - min_y) / denom) * plot_h
        points.append((x, y))
    return points


def axis_ticks(min_y: float, max_y: float, count: int = 5) -> List[float]:
    return [min_y + ((max_y - min_y) * idx) / (count - 1) for idx in range(count)]


def polyline_svg(points: Sequence[Tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def load_prediction(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def render_comparison_svg(
    horizon: int,
    prediction_files: Sequence[Path],
    output_path: Path,
    title: str | None = None,
) -> None:
    width = 1120
    height = 560
    margin = {"left": 72, "right": 32, "top": 36, "bottom": 70}
    series = [load_prediction(path) for path in prediction_files]
    ground_truth = [float(value) for value in series[0]["groundTruth"]]
    all_values = ground_truth + [float(value) for item in series for value in item["prediction"]]
    min_y = min(all_values) * 0.94
    max_y = max(all_values) * 1.06
    plot_w = width - margin["left"] - margin["right"]
    plot_h = height - margin["top"] - margin["bottom"]

    y_axis = []
    for tick in axis_ticks(min_y, max_y):
        y = margin["top"] + (1 - (tick - min_y) / (max_y - min_y)) * plot_h
        y_axis.append(
            f'<line x1="{margin["left"]}" y1="{y:.2f}" x2="{width - margin["right"]}" y2="{y:.2f}" stroke="#e5e7eb"/>'
        )
        y_axis.append(
            f'<text x="{margin["left"] - 10}" y="{y + 4:.2f}" text-anchor="end" font-size="12" fill="#4b5563">{tick:.0f}</text>'
        )

    x_axis = []
    for tick in [0, (horizon - 1) // 4, (horizon - 1) // 2, ((horizon - 1) * 3) // 4, horizon - 1]:
        x = margin["left"] + (tick / max(horizon - 1, 1)) * plot_w
        x_axis.append(
            f'<line x1="{x:.2f}" y1="{height - margin["bottom"]}" x2="{x:.2f}" y2="{height - margin["bottom"] + 6}" stroke="#6b7280"/>'
        )
        x_axis.append(
            f'<text x="{x:.2f}" y="{height - margin["bottom"] + 24}" text-anchor="middle" font-size="12" fill="#4b5563">day {tick + 1}</text>'
        )

    lines = [
        f'<polyline points="{polyline_svg(points_for(ground_truth, min_y, max_y, width, height, margin))}" fill="none" stroke="{COLORS["GroundTruth"]}" stroke-width="2.6"/>'
    ]
    for item in series:
        model = str(item["model"])
        pred = [float(value) for value in item["prediction"]]
        lines.append(
            f'<polyline points="{polyline_svg(points_for(pred, min_y, max_y, width, height, margin))}" fill="none" stroke="{COLORS[model]}" stroke-width="2" opacity="0.92"/>'
        )

    legend = []
    legend_items = [("Ground Truth", COLORS["GroundTruth"])] + [
        (MODEL_LABELS[str(item["model"])], COLORS[str(item["model"])]) for item in series
    ]
    for idx, (label, color) in enumerate(legend_items):
        x = margin["left"] + idx * 190
        legend.append(f'<line x1="{x}" y1="522" x2="{x + 30}" y2="522" stroke="{color}" stroke-width="3"/>')
        legend.append(f'<text x="{x + 38}" y="526" font-size="13" fill="#111827">{html.escape(label)}</text>')

    chart_title = title or f"{horizon}-day Forecast: Prediction vs Ground Truth"
    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="{margin["left"]}" y="24" font-size="18" font-weight="700" fill="#111827">{html.escape(chart_title)}</text>
  {' '.join(y_axis)}
  {' '.join(x_axis)}
  <line x1="{margin["left"]}" y1="{height - margin["bottom"]}" x2="{width - margin["right"]}" y2="{height - margin["bottom"]}" stroke="#374151"/>
  <line x1="{margin["left"]}" y1="{margin["top"]}" x2="{margin["left"]}" y2="{height - margin["bottom"]}" stroke="#374151"/>
  <text x="18" y="{margin["top"] + plot_h / 2}" transform="rotate(-90 18 {margin["top"] + plot_h / 2})" text-anchor="middle" font-size="13" fill="#374151">daily global active power</text>
  <text x="{margin["left"] + plot_w / 2}" y="{height - 18}" text-anchor="middle" font-size="13" fill="#374151">forecast horizon</text>
  {' '.join(lines)}
  {' '.join(legend)}
</svg>
'''
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(svg, encoding="utf-8")


def draw_comparison_png(
    horizon: int,
    prediction_files: Sequence[Path],
    output_path: Path,
    title: str | None = None,
) -> None:
    width = 1400
    height = 720
    margin = {"left": 96, "right": 42, "top": 58, "bottom": 96}
    series = [load_prediction(path) for path in prediction_files]
    ground_truth = [float(value) for value in series[0]["groundTruth"]]
    all_values = ground_truth + [float(value) for item in series for value in item["prediction"]]
    min_y = min(all_values) * 0.94
    max_y = max(all_values) * 1.06
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = font(24, bold=True)
    small_font = font(17)
    tick_font = font(15)
    plot_w = width - margin["left"] - margin["right"]
    plot_h = height - margin["top"] - margin["bottom"]

    chart_title = title or f"{horizon}-day Forecast: Prediction vs Ground Truth"
    draw.text((margin["left"], 22), chart_title, fill="#111827", font=title_font)
    for tick in axis_ticks(min_y, max_y):
        y = margin["top"] + (1 - (tick - min_y) / (max_y - min_y)) * plot_h
        draw.line([(margin["left"], y), (width - margin["right"], y)], fill="#e5e7eb", width=1)
        label = f"{tick:.0f}"
        bbox = draw.textbbox((0, 0), label, font=tick_font)
        draw.text((margin["left"] - 12 - (bbox[2] - bbox[0]), y - 8), label, fill="#4b5563", font=tick_font)
    for tick in [0, (horizon - 1) // 4, (horizon - 1) // 2, ((horizon - 1) * 3) // 4, horizon - 1]:
        x = margin["left"] + (tick / max(horizon - 1, 1)) * plot_w
        draw.line([(x, height - margin["bottom"]), (x, height - margin["bottom"] + 7)], fill="#6b7280", width=1)
        label = f"day {tick + 1}"
        bbox = draw.textbbox((0, 0), label, font=tick_font)
        draw.text((x - (bbox[2] - bbox[0]) / 2, height - margin["bottom"] + 14), label, fill="#4b5563", font=tick_font)
    draw.line(
        [(margin["left"], height - margin["bottom"]), (width - margin["right"], height - margin["bottom"])],
        fill="#374151",
        width=2,
    )
    draw.line([(margin["left"], margin["top"]), (margin["left"], height - margin["bottom"])], fill="#374151", width=2)

    draw.line(points_for(ground_truth, min_y, max_y, width, height, margin), fill=hex_to_rgb(COLORS["GroundTruth"]), width=4)
    for item in series:
        model = str(item["model"])
        pred = [float(value) for value in item["prediction"]]
        draw.line(points_for(pred, min_y, max_y, width, height, margin), fill=hex_to_rgb(COLORS[model]), width=3)

    legend_items = [("Ground Truth", COLORS["GroundTruth"])] + [
        (MODEL_LABELS[str(item["model"])], COLORS[str(item["model"])]) for item in series
    ]
    for idx, (label, color) in enumerate(legend_items):
        x = margin["left"] + idx * 230
        y = height - 48
        draw.line([(x, y), (x + 40, y)], fill=hex_to_rgb(color), width=5)
        draw.text((x + 50, y - 10), label, fill="#111827", font=small_font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def ordered_summary_rows(summary_path: Path | None = None) -> List[Dict[str, object]]:
    rows = read_csv(summary_path or project_path("results", "metrics_summary.csv"))
    order = {"lstm": 0, "transformer": 1, "fd_da_net": 2, "cnn_transformer": 3}
    return sorted(rows, key=lambda row: (int(row["horizon"]), order.get(str(row["model"]), 99)))


def models_available(results_dir: Path, horizon: int, seed: int, models: Sequence[str]) -> bool:
    return all((results_dir / "predictions" / f"{model}_h{horizon}_seed{seed}.json").exists() for model in models)


def models_for_results(results_dir: Path, horizons: Sequence[int], seed: int) -> List[str]:
    if all(models_available(results_dir, horizon, seed, ACTIVE_MODELS) for horizon in horizons):
        return ACTIVE_MODELS
    if all(models_available(results_dir, horizon, seed, LEGACY_MODELS) for horizon in horizons):
        return LEGACY_MODELS
    return ACTIVE_MODELS


def render_metrics_svg(
    rows: Sequence[Dict[str, object]],
    output_path: Path,
    mean_key: str = "mse_mean",
    std_key: str = "mse_std",
    title: str = "Mean MSE by Model and Forecast Length",
) -> None:
    width = 1080
    height = 520
    margin = {"left": 76, "right": 36, "top": 42, "bottom": 90}
    numeric_rows = [{**row, mean_key: float(row[mean_key]), std_key: float(row[std_key])} for row in rows]
    max_value = max(row[mean_key] + row[std_key] for row in numeric_rows) * 1.12
    bar_w = 64
    gap = 34
    plot_h = height - margin["top"] - margin["bottom"]

    def y(value: float) -> float:
        return margin["top"] + (1 - value / max_value) * plot_h

    grid = []
    for tick in axis_ticks(0, max_value):
        yy = y(tick)
        grid.append(f'<line x1="{margin["left"]}" y1="{yy:.2f}" x2="{width - margin["right"]}" y2="{yy:.2f}" stroke="#e5e7eb"/>')
        tick_label = f"{tick:.4f}" if max_value < 100 else f"{tick:.0f}"
        grid.append(f'<text x="{margin["left"] - 10}" y="{yy + 4:.2f}" text-anchor="end" font-size="12" fill="#4b5563">{tick_label}</text>')
    bars = []
    for idx, row in enumerate(numeric_rows):
        x = margin["left"] + idx * (bar_w + gap)
        top = y(row[mean_key])
        h = height - margin["bottom"] - top
        err_top = y(row[mean_key] + row[std_key])
        err_bottom = y(max(row[mean_key] - row[std_key], 0))
        model = str(row["model"])
        bars.append(f'<rect x="{x}" y="{top:.2f}" width="{bar_w}" height="{h:.2f}" fill="{COLORS[model]}" rx="3"/>')
        bars.append(f'<line x1="{x + bar_w / 2:.2f}" y1="{err_top:.2f}" x2="{x + bar_w / 2:.2f}" y2="{err_bottom:.2f}" stroke="#111827"/>')
        bars.append(f'<line x1="{x + bar_w / 2 - 10:.2f}" y1="{err_top:.2f}" x2="{x + bar_w / 2 + 10:.2f}" y2="{err_top:.2f}" stroke="#111827"/>')
        bars.append(f'<line x1="{x + bar_w / 2 - 10:.2f}" y1="{err_bottom:.2f}" x2="{x + bar_w / 2 + 10:.2f}" y2="{err_bottom:.2f}" stroke="#111827"/>')
        label = f"{row[mean_key]:.4f}" if row[mean_key] < 100 else f"{row[mean_key]:.0f}"
        bars.append(f'<text x="{x + bar_w / 2:.2f}" y="{top - 7:.2f}" text-anchor="middle" font-size="11" fill="#111827">{label}</text>')
        bars.append(f'<text x="{x + bar_w / 2:.2f}" y="{height - margin["bottom"] + 20}" text-anchor="middle" font-size="11" fill="#374151">{MODEL_LABELS[model]}</text>')
        bars.append(f'<text x="{x + bar_w / 2:.2f}" y="{height - margin["bottom"] + 38}" text-anchor="middle" font-size="11" fill="#6b7280">{row["horizon"]}d</text>')
    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="{margin["left"]}" y="26" font-size="18" font-weight="700" fill="#111827">{html.escape(title)}</text>
  {' '.join(grid)}
  <line x1="{margin["left"]}" y1="{height - margin["bottom"]}" x2="{width - margin["right"]}" y2="{height - margin["bottom"]}" stroke="#374151"/>
  <line x1="{margin["left"]}" y1="{margin["top"]}" x2="{margin["left"]}" y2="{height - margin["bottom"]}" stroke="#374151"/>
  {' '.join(bars)}
</svg>
'''
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(svg, encoding="utf-8")


def draw_metrics_png(
    rows: Sequence[Dict[str, object]],
    output_path: Path,
    mean_key: str = "mse_mean",
    std_key: str = "mse_std",
    title: str = "Mean MSE by Model and Forecast Length",
) -> None:
    width = 1350
    height = 680
    margin = {"left": 110, "right": 48, "top": 74, "bottom": 124}
    numeric_rows = [{**row, mean_key: float(row[mean_key]), std_key: float(row[std_key])} for row in rows]
    max_value = max(row[mean_key] + row[std_key] for row in numeric_rows) * 1.12
    bar_w = 78
    gap = 50
    plot_h = height - margin["top"] - margin["bottom"]
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = font(25, bold=True)
    label_font = font(16)
    small_font = font(14)

    def y(value: float) -> float:
        return margin["top"] + (1 - value / max_value) * plot_h

    draw.text((margin["left"], 26), title, fill="#111827", font=title_font)
    for tick in axis_ticks(0, max_value):
        yy = y(tick)
        draw.line([(margin["left"], yy), (width - margin["right"], yy)], fill="#e5e7eb", width=1)
        label = f"{tick:.4f}" if max_value < 100 else f"{tick:.0f}"
        bbox = draw.textbbox((0, 0), label, font=small_font)
        draw.text((margin["left"] - 12 - (bbox[2] - bbox[0]), yy - 8), label, fill="#4b5563", font=small_font)
    draw.line([(margin["left"], height - margin["bottom"]), (width - margin["right"], height - margin["bottom"])], fill="#374151", width=2)
    draw.line([(margin["left"], margin["top"]), (margin["left"], height - margin["bottom"])], fill="#374151", width=2)
    for idx, row in enumerate(numeric_rows):
        x = margin["left"] + idx * (bar_w + gap)
        top = y(row[mean_key])
        bottom = height - margin["bottom"]
        model = str(row["model"])
        draw.rectangle([x, top, x + bar_w, bottom], fill=hex_to_rgb(COLORS[model]))
        err_top = y(row[mean_key] + row[std_key])
        err_bottom = y(max(row[mean_key] - row[std_key], 0))
        mid = x + bar_w / 2
        draw.line([(mid, err_top), (mid, err_bottom)], fill="#111827", width=2)
        draw.line([(mid - 12, err_top), (mid + 12, err_top)], fill="#111827", width=2)
        draw.line([(mid - 12, err_bottom), (mid + 12, err_bottom)], fill="#111827", width=2)
        label = f"{row[mean_key]:.4f}" if row[mean_key] < 100 else f"{row[mean_key]:.0f}"
        bbox = draw.textbbox((0, 0), label, font=small_font)
        draw.text((mid - (bbox[2] - bbox[0]) / 2, top - 24), label, fill="#111827", font=small_font)
        model_label = MODEL_LABELS[model]
        bbox = draw.textbbox((0, 0), model_label, font=label_font)
        draw.text((mid - (bbox[2] - bbox[0]) / 2, bottom + 18), model_label, fill="#374151", font=label_font)
        horizon_label = f"{row['horizon']}d"
        bbox = draw.textbbox((0, 0), horizon_label, font=small_font)
        draw.text((mid - (bbox[2] - bbox[0]) / 2, bottom + 44), horizon_label, fill="#6b7280", font=small_font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experiment figures.")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    config = read_json(project_path("config", "project_config.json"))
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = project_path(args.results_dir)
    output_dir = results_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    horizons = [int(value) for value in config["horizons"]]
    seed = int(config["seeds"][0])
    plot_models = models_for_results(results_dir, horizons, seed)
    for horizon in horizons:
        files = [
            results_dir / "predictions" / f"{model}_h{horizon}_seed{seed}.json"
            for model in plot_models
        ]
        existing = [path for path in files if path.exists()]
        if len(existing) != 3:
            raise FileNotFoundError(f"Expected 3 prediction files for horizon {horizon}, found {len(existing)}")
        render_comparison_svg(horizon, existing, output_dir / f"comparison_h{horizon}.svg")
        draw_comparison_png(horizon, existing, output_dir / f"comparison_h{horizon}.png")
    rows = ordered_summary_rows(results_dir / "metrics_summary.csv")
    render_metrics_svg(rows, output_dir / "metrics_mse.svg")
    draw_metrics_png(rows, output_dir / "metrics_mse.png")
    render_metrics_svg(
        rows,
        output_dir / "metrics_mse_normalized.svg",
        "mse_normalized_mean",
        "mse_normalized_std",
        "Normalized Test MSE by Model and Forecast Length",
    )
    draw_metrics_png(
        rows,
        output_dir / "metrics_mse_normalized.png",
        "mse_normalized_mean",
        "mse_normalized_std",
        "Normalized Test MSE by Model and Forecast Length",
    )
    render_metrics_svg(
        rows,
        output_dir / "metrics_mae_normalized.svg",
        "mae_normalized_mean",
        "mae_normalized_std",
        "Normalized Test MAE by Model and Forecast Length",
    )
    draw_metrics_png(
        rows,
        output_dir / "metrics_mae_normalized.png",
        "mae_normalized_mean",
        "mae_normalized_std",
        "Normalized Test MAE by Model and Forecast Length",
    )
    train_horizon = 90
    train_files = [
        results_dir / "predictions" / f"{model}_h{train_horizon}_seed{seed}_train.json"
        for model in plot_models
    ]
    if all(path.exists() for path in train_files):
        title = "Training Set: 90-day Forecast vs Ground Truth"
        render_comparison_svg(
            train_horizon,
            train_files,
            output_dir / "training_comparison_h90.svg",
            title,
        )
        draw_comparison_png(
            train_horizon,
            train_files,
            output_dir / "training_comparison_h90.png",
            title,
        )
    print(f"Wrote comparison and metric figures to {output_dir}")


if __name__ == "__main__":
    main()

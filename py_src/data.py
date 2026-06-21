from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class SplitData:
    x: torch.Tensor
    y: torch.Tensor
    y_raw: List[List[float]]
    target_dates: List[List[str]]
    samples: List[Dict[str, object]]


@dataclass
class ForecastDataset:
    config: Dict[str, object]
    horizon: int
    feature_count: int
    scaler: Dict[str, object]
    train: SplitData
    val: SplitData
    test: SplitData
    daily_rows: List[Dict[str, object]]


def project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)


def read_json(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Dict[str, object]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def to_number_row(row: Dict[str, str], columns: Sequence[str]) -> Dict[str, object]:
    converted: Dict[str, object] = {"date": row["date"]}
    for column in columns:
        try:
            value = float(row[column])
        except (KeyError, TypeError, ValueError):
            value = 0.0
        if not math.isfinite(value):
            value = 0.0
        converted[column] = value
    return converted


def parse_sample_rows(rows: Iterable[Dict[str, str]]) -> List[Dict[str, object]]:
    parsed = []
    for row in rows:
        parsed.append(
            {
                "sample_id": int(row["sample_id"]),
                "split": row["split"],
                "input_start_idx": int(row["input_start_idx"]),
                "input_end_idx": int(row["input_end_idx"]),
                "target_start_idx": int(row["target_start_idx"]),
                "target_end_idx": int(row["target_end_idx"]),
                "input_start_date": row["input_start_date"],
                "input_end_date": row["input_end_date"],
                "target_start_date": row["target_start_date"],
                "target_end_date": row["target_end_date"],
            }
        )
    return parsed


def compute_scaler_from_samples(
    rows: Sequence[Dict[str, object]],
    samples: Sequence[Dict[str, object]],
    feature_columns: Sequence[str],
    target_column: str,
) -> Dict[str, object]:
    feature_sums = [0.0 for _ in feature_columns]
    feature_sq_sums = [0.0 for _ in feature_columns]
    feature_count = 0
    target_sum = 0.0
    target_sq_sum = 0.0
    target_count = 0

    for sample in samples:
        for idx in range(int(sample["input_start_idx"]), int(sample["input_end_idx"]) + 1):
            for col_idx, column in enumerate(feature_columns):
                value = float(rows[idx][column])
                feature_sums[col_idx] += value
                feature_sq_sums[col_idx] += value * value
            feature_count += 1
        for idx in range(int(sample["target_start_idx"]), int(sample["target_end_idx"]) + 1):
            value = float(rows[idx][target_column])
            target_sum += value
            target_sq_sum += value * value
            target_count += 1

    feature_mean = [value / feature_count for value in feature_sums]
    feature_std = []
    for sum_sq, mean in zip(feature_sq_sums, feature_mean):
        variance = max(sum_sq / feature_count - mean * mean, 1e-8)
        feature_std.append(math.sqrt(variance))
    target_mean = target_sum / target_count
    target_std = math.sqrt(max(target_sq_sum / target_count - target_mean * target_mean, 1e-8))

    return {
        "featureMean": feature_mean,
        "featureStd": feature_std,
        "targetMean": target_mean,
        "targetStd": target_std,
    }


def make_arrays(
    rows: Sequence[Dict[str, object]],
    samples: Sequence[Dict[str, object]],
    feature_columns: Sequence[str],
    target_column: str,
    scaler: Dict[str, object],
) -> SplitData:
    feature_mean = scaler["featureMean"]
    feature_std = scaler["featureStd"]
    target_mean = float(scaler["targetMean"])
    target_std = float(scaler["targetStd"])
    x_rows: List[List[List[float]]] = []
    y_rows: List[List[float]] = []
    y_raw: List[List[float]] = []
    target_dates: List[List[str]] = []

    for sample in samples:
        x_sample = []
        for idx in range(int(sample["input_start_idx"]), int(sample["input_end_idx"]) + 1):
            x_sample.append(
                [
                    (float(rows[idx][column]) - float(feature_mean[col_idx])) / float(feature_std[col_idx])
                    for col_idx, column in enumerate(feature_columns)
                ]
            )
        y_sample = []
        y_raw_sample = []
        date_sample = []
        for idx in range(int(sample["target_start_idx"]), int(sample["target_end_idx"]) + 1):
            value = float(rows[idx][target_column])
            y_raw_sample.append(value)
            y_sample.append((value - target_mean) / target_std)
            date_sample.append(str(rows[idx]["date"]))
        x_rows.append(x_sample)
        y_rows.append(y_sample)
        y_raw.append(y_raw_sample)
        target_dates.append(date_sample)

    return SplitData(
        x=torch.tensor(x_rows, dtype=torch.float32),
        y=torch.tensor(y_rows, dtype=torch.float32),
        y_raw=y_raw,
        target_dates=target_dates,
        samples=[dict(sample) for sample in samples],
    )


def load_dataset(horizon: int) -> ForecastDataset:
    config = read_json(project_path("config", "project_config.json"))
    feature_columns = list(config["featureColumns"])
    target_column = str(config["targetColumn"])
    daily_rows = [
        to_number_row(row, feature_columns)
        for row in read_csv(project_path("data", "processed", "daily_power_weather.csv"))
    ]
    sample_rows = parse_sample_rows(read_csv(project_path("data", "samples", f"samples_h{horizon}.csv")))
    train_all = [sample for sample in sample_rows if sample["split"] == "train"]
    test_samples = [sample for sample in sample_rows if sample["split"] == "test"]
    val_count = max(1, math.floor(len(train_all) * float(config["validationRatio"])))
    train_samples = train_all[: len(train_all) - val_count]
    val_samples = train_all[len(train_all) - val_count :]
    scaler = compute_scaler_from_samples(daily_rows, train_samples, feature_columns, target_column)

    return ForecastDataset(
        config=config,
        horizon=horizon,
        feature_count=len(feature_columns),
        scaler=scaler,
        train=make_arrays(daily_rows, train_samples, feature_columns, target_column, scaler),
        val=make_arrays(daily_rows, val_samples, feature_columns, target_column, scaler),
        test=make_arrays(daily_rows, test_samples, feature_columns, target_column, scaler),
        daily_rows=daily_rows,
    )


def inverse_target_rows(values: Sequence[Sequence[float]], scaler: Dict[str, object]) -> List[List[float]]:
    target_mean = float(scaler["targetMean"])
    target_std = float(scaler["targetStd"])
    return [[float(value) * target_std + target_mean for value in row] for row in values]

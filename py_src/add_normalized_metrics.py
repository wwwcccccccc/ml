from __future__ import annotations

import argparse
from pathlib import Path

from .data import load_dataset, project_path, read_csv
from .train import save_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Add exact MinMax-normalized test metrics to existing results.")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = project_path(args.results_dir)
    rows = read_csv(results_dir / "metrics_runs.csv")
    target_scales = {}
    for horizon in sorted({int(row["horizon"]) for row in rows}):
        dataset = load_dataset(horizon)
        if dataset.scaler.get("type") != "minmax":
            raise ValueError("Exact conversion is only supported for MinMax-scaled results.")
        target_scales[horizon] = float(dataset.scaler["targetScale"])

    for row in rows:
        scale = target_scales[int(row["horizon"])]
        row["mse_normalized"] = float(row["mse"]) / (scale * scale)
        row["mae_normalized"] = float(row["mae"]) / scale
    save_metrics(rows, results_dir)
    print(f"Added normalized test metrics to {results_dir}")


if __name__ == "__main__":
    main()

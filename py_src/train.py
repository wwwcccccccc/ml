from __future__ import annotations

import argparse
import copy
import math
import os
import platform
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import (
    ForecastDataset,
    inverse_target_rows,
    load_dataset,
    project_path,
    read_json,
    write_csv,
    write_json,
)
from .models import build_model


MODEL_NAMES = [
    "lstm",
    "lstm_32",
    "lstm_64",
    "lstm_2x32",
    "lstm_2x64",
    "transformer",
    "cnn_transformer",
    "cnn_transformer_freq",
    "cnn_transformer_residual",
    "cnn_transformer_freq_residual",
    "fd_da_net",
    "tcn_freq_revin",
    "lstm_freq_revin",
    "target_linear",
    "target_nlinear",
    "multivar_nlinear",
    "improved_time",
    "improved_time_residual",
    "improved_time_residual_fft",
    "improved_time_residual_attn",
    "improved_full_residual",
]
MODEL_ALIASES: Dict[str, str] = {}
METRIC_COLUMNS = [
    "model",
    "horizon",
    "seed",
    "mse",
    "mae",
    "mse_normalized",
    "mae_normalized",
    "train_loss_final",
    "val_loss_final",
    "best_epoch",
    "epochs_trained",
    "early_stopped",
    "seconds",
]


def parse_int_list(value: str) -> List[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_str_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def canonical_model_name(model_name: str) -> str:
    return MODEL_ALIASES.get(model_name, model_name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def flatten(rows: Sequence[Sequence[float]]) -> List[float]:
    return [value for row in rows for value in row]


def mse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    return sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true)


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def frequency_magnitude_loss(y_pred: torch.Tensor, y_true: torch.Tensor, top_k: int) -> torch.Tensor:
    pred_freq = torch.fft.rfft(y_pred, dim=1, norm="ortho")
    true_freq = torch.fft.rfft(y_true, dim=1, norm="ortho")
    usable = min(top_k, pred_freq.shape[1] - 1)
    if usable <= 0:
        return torch.zeros((), device=y_pred.device, dtype=y_pred.dtype)
    return nn.functional.mse_loss(torch.abs(pred_freq[:, 1 : usable + 1]), torch.abs(true_freq[:, 1 : usable + 1]))


def model_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    loss_fn: nn.Module,
    frequency_weight: float,
    frequency_top_k: int,
) -> torch.Tensor:
    loss = loss_fn(y_pred, y_true)
    if frequency_weight <= 0:
        return loss
    return loss + frequency_weight * frequency_magnitude_loss(y_pred, y_true, frequency_top_k)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    avg = mean(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / (len(values) - 1))


def make_loader(dataset: ForecastDataset, split: str, batch_size: int, seed: int, device: torch.device) -> DataLoader:
    data = getattr(dataset, split)
    tensor_dataset = TensorDataset(data.x, data.y)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        tensor_dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        generator=generator,
        pin_memory=(device.type == "cuda"),
    )


def evaluate_loss(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    batch_size: int,
    frequency_weight: float = 0.0,
    frequency_top_k: int = 16,
) -> float:
    model.eval()
    loss_fn = nn.MSELoss()
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = x[start : start + batch_size].to(device, non_blocking=True)
            yb = y[start : start + batch_size].to(device, non_blocking=True)
            pred = model(xb)
            batch_loss = model_loss(pred, yb, loss_fn, frequency_weight, frequency_top_k)
            total += float(batch_loss.item()) * yb.shape[0]
            count += yb.shape[0]
    return total / max(count, 1)


def scheduler_for(
    optimizer: torch.optim.Optimizer,
    config: Dict[str, object],
    model_name: str,
    epochs: int,
) -> torch.optim.lr_scheduler.LambdaLR | None:
    scheduler_config = dict(config.get("scheduler", {}).get(model_name, {}))
    if not scheduler_config.get("enabled", False):
        return None
    warmup_epochs = max(1, int(scheduler_config.get("warmupEpochs", 5)))

    def lr_lambda(epoch_index: int) -> float:
        epoch = epoch_index + 1
        if epoch <= warmup_epochs:
            return epoch / warmup_epochs
        if epochs <= warmup_epochs:
            return 1.0
        progress = (epoch - warmup_epochs) / (epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def predict_rows(model: nn.Module, x: torch.Tensor, device: torch.device, batch_size: int) -> List[List[float]]:
    model.eval()
    rows: List[List[float]] = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = x[start : start + batch_size].to(device, non_blocking=True)
            pred = model(xb).detach().cpu().tolist()
            rows.extend(pred)
    return rows


def train_one(
    dataset: ForecastDataset,
    model_name: str,
    seed: int,
    device: torch.device,
    output_dir: Path | None = None,
) -> Dict[str, object]:
    model_name = canonical_model_name(model_name)
    set_seed(seed)
    config = dataset.config
    batch_size = int(config["batchSize"])
    epochs = int(config["epochs"][model_name])
    learning_rate = float(config["learningRate"][model_name])
    model = build_model(model_name, config, dataset.feature_count, dataset.horizon).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    scheduler = scheduler_for(optimizer, config, model_name, epochs)
    frequency_loss_config = dict(config.get("frequencyLoss", {}))
    frequency_models = set(str(item) for item in frequency_loss_config.get("models", []))
    frequency_weight = float(frequency_loss_config.get("weight", 0.0)) if model_name in frequency_models else 0.0
    frequency_top_k = int(frequency_loss_config.get("topK", 16))
    train_loader = make_loader(dataset, "train", batch_size, seed, device)
    early_config = config.get("earlyStopping", {})
    early_enabled = bool(early_config.get("enabled", False))
    patience = int(early_config.get("patience", 15))
    min_delta = float(early_config.get("minDelta", 0.0))
    best_val_loss = math.inf
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    epochs_trained = 0
    early_stopped = False
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epochs_trained = epoch
        model.train()
        running = 0.0
        seen = 0
        for xb_cpu, yb_cpu in train_loader:
            xb = xb_cpu.to(device, non_blocking=True)
            yb = yb_cpu.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = model_loss(pred, yb, loss_fn, frequency_weight, frequency_top_k)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * yb.shape[0]
            seen += yb.shape[0]
        train_epoch_loss = running / max(seen, 1)
        val_epoch_loss = evaluate_loss(
            model,
            dataset.val.x,
            dataset.val.y,
            device,
            batch_size,
            frequency_weight,
            frequency_top_k,
        )
        if val_epoch_loss < best_val_loss - min_delta:
            best_val_loss = val_epoch_loss
            best_epoch = epoch
            if early_enabled:
                best_state = copy.deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(
                f"  epoch {epoch:03d}/{epochs}: train_loss={train_epoch_loss:.6f}, "
                f"val_loss={val_epoch_loss:.6f}, best_epoch={best_epoch}",
                flush=True,
            )
        if early_enabled and epochs_without_improvement >= patience:
            early_stopped = True
            print(
                f"  early stopping at epoch {epoch:03d}; restoring epoch {best_epoch} "
                f"with val_loss={best_val_loss:.6f}",
                flush=True,
            )
            break
        if scheduler is not None:
            scheduler.step()

    if early_enabled and best_state is not None:
        model.load_state_dict({key: value.to(device) for key, value in best_state.items()})
    train_loss = evaluate_loss(model, dataset.train.x, dataset.train.y, device, batch_size, frequency_weight, frequency_top_k)
    val_loss = evaluate_loss(model, dataset.val.x, dataset.val.y, device, batch_size, frequency_weight, frequency_top_k)
    pred_norm = predict_rows(model, dataset.test.x, device, batch_size)
    true_norm_flat = flatten(dataset.test.y.tolist())
    pred_norm_flat = flatten(pred_norm)
    normalized_metrics = {
        "mse": mse(true_norm_flat, pred_norm_flat),
        "mae": mae(true_norm_flat, pred_norm_flat),
    }
    pred_raw = inverse_target_rows(pred_norm, dataset.scaler)
    true_flat = flatten(dataset.test.y_raw)
    pred_flat = flatten(pred_raw)
    metrics = {"mse": mse(true_flat, pred_flat), "mae": mae(true_flat, pred_flat)}
    seconds = time.time() - start_time
    result_dir = output_dir or project_path("results")
    save_representative_prediction(dataset, model_name, seed, pred_raw, result_dir)
    save_representative_train_prediction(dataset, model, model_name, seed, device, result_dir)
    return {
        "model": model_name,
        "horizon": dataset.horizon,
        "seed": seed,
        "mse": metrics["mse"],
        "mae": metrics["mae"],
        "mse_normalized": normalized_metrics["mse"],
        "mae_normalized": normalized_metrics["mae"],
        "train_loss_final": train_loss,
        "val_loss_final": val_loss,
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
        "early_stopped": early_stopped,
        "seconds": seconds,
    }


def save_representative_prediction(
    dataset: ForecastDataset,
    model_name: str,
    seed: int,
    pred_raw: Sequence[Sequence[float]],
    output_dir: Path,
) -> None:
    first_seed = int(dataset.config["seeds"][0])
    if seed != first_seed:
        return
    sample_index = math.floor(len(dataset.test.samples) * 0.65)
    write_json(
        output_dir / "predictions" / f"{model_name}_h{dataset.horizon}_seed{seed}.json",
        {
            "model": model_name,
            "horizon": dataset.horizon,
            "seed": seed,
            "sample": dataset.test.samples[sample_index],
            "dates": dataset.test.target_dates[sample_index],
            "groundTruth": dataset.test.y_raw[sample_index],
            "prediction": list(pred_raw[sample_index]),
        },
    )


def save_representative_train_prediction(
    dataset: ForecastDataset,
    model: nn.Module,
    model_name: str,
    seed: int,
    device: torch.device,
    output_dir: Path,
) -> None:
    first_seed = int(dataset.config["seeds"][0])
    if seed != first_seed:
        return
    sample_index = math.floor(len(dataset.train.samples) * 0.65)
    pred_norm = predict_rows(model, dataset.train.x[sample_index : sample_index + 1], device, 1)
    pred_raw = inverse_target_rows(pred_norm, dataset.scaler)[0]
    write_json(
        output_dir / "predictions" / f"{model_name}_h{dataset.horizon}_seed{seed}_train.json",
        {
            "model": model_name,
            "horizon": dataset.horizon,
            "seed": seed,
            "split": "train",
            "sample": dataset.train.samples[sample_index],
            "dates": dataset.train.target_dates[sample_index],
            "groundTruth": dataset.train.y_raw[sample_index],
            "prediction": pred_raw,
        },
    )


def aggregate_metrics(rows: Iterable[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        key = f"{row['model']}|{row['horizon']}"
        groups.setdefault(key, []).append(row)
    summary = []
    for key, group_rows in groups.items():
        model, horizon = key.split("|")
        mses = [float(row["mse"]) for row in group_rows]
        maes = [float(row["mae"]) for row in group_rows]
        normalized_mses = [float(row["mse_normalized"]) for row in group_rows]
        normalized_maes = [float(row["mae_normalized"]) for row in group_rows]
        summary.append(
            {
                "model": model,
                "horizon": int(horizon),
                "runs": len(group_rows),
                "mse_mean": mean(mses),
                "mse_std": std(mses),
                "mae_mean": mean(maes),
                "mae_std": std(maes),
                "mse_normalized_mean": mean(normalized_mses),
                "mse_normalized_std": std(normalized_mses),
                "mae_normalized_mean": mean(normalized_maes),
                "mae_normalized_std": std(normalized_maes),
            }
        )
    return summary


def save_metrics(rows: Sequence[Dict[str, object]], output_dir: Path | None = None) -> None:
    result_dir = output_dir or project_path("results")
    write_csv(result_dir / "metrics_runs.csv", rows, METRIC_COLUMNS)
    summary = aggregate_metrics(rows)
    write_csv(
        result_dir / "metrics_summary.csv",
        summary,
        [
            "model",
            "horizon",
            "runs",
            "mse_mean",
            "mse_std",
            "mae_mean",
            "mae_std",
            "mse_normalized_mean",
            "mse_normalized_std",
            "mae_normalized_mean",
            "mae_normalized_std",
        ],
    )
    write_json(result_dir / "metrics_summary.json", summary)


def write_environment_info(device: torch.device, output_dir: Path, config: Dict[str, object]) -> None:
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    write_json(
        output_dir / "environment.json",
        {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "torch_cuda": torch.version.cuda,
            "device": str(device),
            "gpu_name": gpu_name,
            "early_stopping": config.get("earlyStopping", {}),
            "scaler": config.get("scaler", {}),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PyTorch forecasting experiments.")
    parser.add_argument("--models", default=os.environ.get("ONLY_MODEL", ",".join(MODEL_NAMES)))
    parser.add_argument("--horizons", default=os.environ.get("ONLY_HORIZON", ""))
    parser.add_argument("--seeds", default=os.environ.get("ONLY_SEED", ""))
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--disable-early-stopping", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    config = read_json(project_path("config", "project_config.json"))
    if args.disable_early_stopping:
        config["earlyStopping"]["enabled"] = False
    if os.environ.get("SMOKE_TEST") == "1":
        config["epochs"]["lstm"] = 1
        config["epochs"]["transformer"] = 1
        config["epochs"]["fd_da_net"] = 1
        config["seeds"] = [int(config["seeds"][0])]

    model_names = []
    for raw_model in parse_str_list(args.models):
        model = canonical_model_name(raw_model)
        if model in MODEL_NAMES and model not in model_names:
            model_names.append(model)
    horizons = parse_int_list(args.horizons) if args.horizons else [int(value) for value in config["horizons"]]
    seeds = parse_int_list(args.seeds) if args.seeds else [int(value) for value in config["seeds"]]
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is not available. Re-run with GPU access or pass --allow-cpu for debugging only.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    write_environment_info(device, output_dir, config)
    print(
        f"Using Python {platform.python_version()}, PyTorch {torch.__version__}, "
        f"CUDA {torch.version.cuda}, device={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}",
        flush=True,
    )

    metric_rows: List[Dict[str, object]] = []
    for horizon in horizons:
        dataset = load_dataset(horizon)
        dataset.config["batchSize"] = int(config["batchSize"])
        dataset.config["epochs"] = dict(config["epochs"])
        dataset.config["seeds"] = list(config["seeds"])
        dataset.config["earlyStopping"] = dict(config["earlyStopping"])
        print(
            f"Dataset h={horizon}: train={dataset.train.x.shape[0]}, val={dataset.val.x.shape[0]}, "
            f"test={dataset.test.x.shape[0]}, features={dataset.feature_count}",
            flush=True,
        )
        for model_name in model_names:
            for seed in seeds:
                print(f"Training {model_name} horizon={horizon} seed={seed}...", flush=True)
                row = train_one(dataset, model_name, seed, device, output_dir)
                metric_rows.append(row)
                save_metrics(metric_rows, output_dir)
                print(
                    f"Done {model_name} h={horizon} seed={seed}: "
                    f"MSE={float(row['mse']):.3f}, MAE={float(row['mae']):.3f}, "
                    f"{float(row['seconds']):.1f}s",
                    flush=True,
                )
    save_metrics(metric_rows, output_dir)
    print(f"Wrote metrics and predictions to {output_dir}", flush=True)


if __name__ == "__main__":
    main()

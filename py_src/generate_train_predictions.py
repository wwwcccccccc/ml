from __future__ import annotations

import argparse
import platform

import torch

from .data import load_dataset, project_path, read_json
from .train import MODEL_NAMES, train_one


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate representative training-set predictions.")
    parser.add_argument("--horizon", type=int, default=90)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to reproduce the A100 experiment predictions.")
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    config = read_json(project_path("config", "project_config.json"))
    seed = int(config["seeds"][0])
    dataset = load_dataset(args.horizon)
    print(
        f"Using Python {platform.python_version()}, PyTorch {torch.__version__}, "
        f"device={torch.cuda.get_device_name(0)}",
        flush=True,
    )
    for model_name in MODEL_NAMES:
        print(f"Generating train prediction for {model_name} h={args.horizon} seed={seed}...", flush=True)
        row = train_one(dataset, model_name, seed, device, project_path("results"))
        print(
            f"Done {model_name}: best_epoch={row['best_epoch']}, epochs_trained={row['epochs_trained']}",
            flush=True,
        )
    print("Wrote representative training predictions to results/predictions", flush=True)


if __name__ == "__main__":
    main()

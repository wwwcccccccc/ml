from __future__ import annotations

import math

import torch
from torch import nn


class LSTMForecaster(nn.Module):
    def __init__(self, input_window: int, feature_count: int, horizon: int, units: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(feature_count, units, num_layers=1, batch_first=True)
        self.output = nn.Linear(units, horizon)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for name, parameter in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(parameter)
            elif "bias" in name:
                nn.init.zeros_(parameter)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.lstm(x)
        return self.output(encoded[:, -1, :])


class PositionalEncoding(nn.Module):
    def __init__(self, input_window: int, d_model: int) -> None:
        super().__init__()
        positions = torch.arange(input_window, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(input_window, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1], :]


class TransformerForecaster(nn.Module):
    def __init__(
        self,
        input_window: int,
        feature_count: int,
        horizon: int,
        d_model: int,
        d_ff: int,
    ) -> None:
        super().__init__()
        self.input_window = input_window
        self.d_model = d_model
        self.input_projection = nn.Linear(feature_count, d_model)
        self.positional = PositionalEncoding(input_window, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=1,
            dim_feedforward=d_ff,
            dropout=0.0,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.output = nn.Linear(input_window * d_model, horizon)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.input_projection.weight)
        nn.init.zeros_(self.input_projection.bias)
        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.input_projection(x)
        hidden = self.positional(hidden)
        return self.encoder(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encode(x)
        return self.output(encoded.reshape(encoded.shape[0], self.input_window * self.d_model))


class CNNTransformerForecaster(TransformerForecaster):
    def __init__(
        self,
        input_window: int,
        feature_count: int,
        horizon: int,
        d_model: int,
        d_ff: int,
        conv_kernel: int,
    ) -> None:
        super().__init__(input_window, feature_count, horizon, d_model, d_ff)
        padding = conv_kernel // 2
        self.conv = nn.Conv1d(feature_count, d_model, kernel_size=conv_kernel, padding=padding)
        self.activation = nn.ReLU()
        del self.input_projection
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def reset_parameters(self) -> None:
        if hasattr(self, "input_projection"):
            nn.init.xavier_uniform_(self.input_projection.weight)
            nn.init.zeros_(self.input_projection.bias)
        if hasattr(self, "output"):
            nn.init.xavier_uniform_(self.output.weight)
            nn.init.zeros_(self.output.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.activation(self.conv(x.transpose(1, 2))).transpose(1, 2)
        hidden = self.positional(hidden)
        return self.encoder(hidden)


def build_model(model_name: str, config: dict, feature_count: int, horizon: int) -> nn.Module:
    input_window = int(config["inputWindow"])
    model_size = config["modelSize"]
    if model_name == "lstm":
        return LSTMForecaster(input_window, feature_count, horizon, int(model_size["lstmUnits"]))
    if model_name == "transformer":
        return TransformerForecaster(
            input_window,
            feature_count,
            horizon,
            int(model_size["dModel"]),
            int(model_size["dFF"]),
        )
    if model_name == "cnn_transformer":
        return CNNTransformerForecaster(
            input_window,
            feature_count,
            horizon,
            int(model_size["dModel"]),
            int(model_size["dFF"]),
            int(model_size["convKernel"]),
        )
    raise ValueError(f"Unknown model: {model_name}")

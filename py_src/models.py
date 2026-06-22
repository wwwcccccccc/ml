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
        self.output = nn.Sequential(
            nn.Linear(input_window * d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, horizon),
        )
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


class FDDANetForecaster(nn.Module):
    """Frequency-Domain Dynamic Attention Network.

    The sequence length is fixed by the sample window, so the learnable spectral
    filter can be kept compact while the FFT/IFFT path remains differentiable.
    """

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
        self.scale = d_model**-0.5
        freq_bins = input_window // 2 + 1

        self.input_projection = nn.Linear(feature_count, d_model)
        self.time_encoder = nn.LSTM(d_model, d_model, num_layers=1, batch_first=True)

        self.freq_real = nn.Parameter(torch.ones(freq_bins, d_model))
        self.freq_imag = nn.Parameter(torch.zeros(freq_bins, d_model))

        self.q_projection = nn.Linear(d_model, d_model)
        self.k_projection = nn.Linear(d_model, d_model)
        self.v_projection = nn.Linear(d_model, d_model)
        self.attn_output = nn.Linear(d_model, d_model)

        self.time_norm = nn.LayerNorm(d_model)
        self.freq_norm = nn.LayerNorm(d_model)
        self.attn_norm = nn.LayerNorm(d_model)
        self.fusion_norm = nn.LayerNorm(d_model)
        self.activation = nn.GELU()

        self.gate = nn.Sequential(
            nn.Linear(feature_count * 2, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, 3),
        )
        self.output = nn.Linear(input_window * d_model, horizon)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.input_projection.weight)
        nn.init.zeros_(self.input_projection.bias)
        for name, parameter in self.time_encoder.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(parameter)
            elif "bias" in name:
                nn.init.zeros_(parameter)
        for module in [
            self.q_projection,
            self.k_projection,
            self.v_projection,
            self.attn_output,
            *[layer for layer in self.gate if isinstance(layer, nn.Linear)],
            *[layer for layer in self.output if isinstance(layer, nn.Linear)],
        ]:
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
        nn.init.ones_(self.freq_real)
        nn.init.zeros_(self.freq_imag)

    def frequency_branch(self, projected: torch.Tensor) -> torch.Tensor:
        freq = torch.fft.rfft(projected, n=self.input_window, dim=1, norm="ortho")
        spectral_filter = torch.complex(self.freq_real, self.freq_imag).unsqueeze(0)
        hidden = torch.fft.irfft(freq * spectral_filter, n=self.input_window, dim=1, norm="ortho")
        return self.freq_norm(self.activation(hidden))

    def frequency_attention(self, hidden: torch.Tensor) -> torch.Tensor:
        q_freq = torch.fft.rfft(self.q_projection(hidden), n=self.input_window, dim=1, norm="ortho")
        k_freq = torch.fft.rfft(self.k_projection(hidden), n=self.input_window, dim=1, norm="ortho")
        v_freq = torch.fft.rfft(self.v_projection(hidden), n=self.input_window, dim=1, norm="ortho")
        score = q_freq * torch.conj(k_freq) * self.scale
        spectral_gate = torch.complex(torch.tanh(score.real), torch.tanh(score.imag))
        attended = torch.fft.irfft(spectral_gate * v_freq, n=self.input_window, dim=1, norm="ortho")
        return self.attn_norm(self.attn_output(attended))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.input_projection(x)
        time_hidden, _ = self.time_encoder(projected)
        h_time = self.time_norm(time_hidden)
        h_freq = self.frequency_branch(projected)
        h_attn = self.frequency_attention(h_time)

        gate_input = torch.cat([x.mean(dim=1), x[:, -1, :]], dim=-1)
        weights = torch.softmax(self.gate(gate_input), dim=-1).unsqueeze(1).unsqueeze(-1)
        fused = weights[:, :, 0] * h_time + weights[:, :, 1] * h_freq + weights[:, :, 2] * h_attn
        fused = self.fusion_norm(fused)
        return self.output(fused.reshape(fused.shape[0], self.input_window * self.d_model))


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
    if model_name in {"fd_da_net", "cnn_transformer"}:
        return FDDANetForecaster(
            input_window,
            feature_count,
            horizon,
            int(model_size["dModel"]),
            int(model_size["dFF"]),
        )
    raise ValueError(f"Unknown model: {model_name}")

from __future__ import annotations

import math

import torch
from torch import nn


class LSTMForecaster(nn.Module):
    def __init__(
        self,
        input_window: int,
        feature_count: int,
        horizon: int,
        units: int,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(feature_count, units, num_layers=num_layers, batch_first=True)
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
        for layer in self.output:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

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
            for layer in self.output:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.activation(self.conv(x.transpose(1, 2))).transpose(1, 2)
        hidden = self.positional(hidden)
        return self.encoder(hidden)


class CNNTransformerImprovedForecaster(nn.Module):
    def __init__(
        self,
        input_window: int,
        feature_count: int,
        horizon: int,
        d_model: int,
        d_ff: int,
        conv_kernel: int,
        include_freq: bool = False,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.input_window = input_window
        self.d_model = d_model
        self.include_freq = include_freq
        self.residual = residual
        padding = conv_kernel // 2
        freq_bins = input_window // 2 + 1

        self.conv = nn.Conv1d(feature_count, d_model, kernel_size=conv_kernel, padding=padding)
        self.activation = nn.GELU()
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
        if include_freq:
            self.freq_real = nn.Parameter(torch.ones(freq_bins, d_model))
            self.freq_imag = nn.Parameter(torch.zeros(freq_bins, d_model))
            self.freq_norm = nn.LayerNorm(d_model)
            self.gate = nn.Sequential(
                nn.Linear(feature_count * 2, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, 2),
            )
            self.fusion_norm = nn.LayerNorm(d_model)
        self.output = nn.Sequential(
            nn.Linear(input_window * d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, horizon),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        for layer in self.output:
            if isinstance(layer, nn.Linear):
                if self.residual and layer is self.output[-1]:
                    nn.init.zeros_(layer.weight)
                    nn.init.zeros_(layer.bias)
                else:
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
        if self.include_freq:
            for layer in self.gate:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
            nn.init.ones_(self.freq_real)
            nn.init.zeros_(self.freq_imag)

    def frequency_branch(self, hidden: torch.Tensor) -> torch.Tensor:
        freq = torch.fft.rfft(hidden, n=self.input_window, dim=1, norm="ortho")
        spectral_filter = torch.complex(self.freq_real, self.freq_imag).unsqueeze(0)
        filtered = torch.fft.irfft(freq * spectral_filter, n=self.input_window, dim=1, norm="ortho")
        return self.freq_norm(self.activation(filtered))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv_hidden = self.activation(self.conv(x.transpose(1, 2))).transpose(1, 2)
        encoded = self.encoder(self.positional(conv_hidden))
        if self.include_freq:
            freq_hidden = self.frequency_branch(conv_hidden)
            gate_input = torch.cat([x.mean(dim=1), x[:, -1, :]], dim=-1)
            weights = torch.softmax(self.gate(gate_input), dim=-1).unsqueeze(1).unsqueeze(-1)
            encoded = self.fusion_norm(weights[:, :, 0] * encoded + weights[:, :, 1] * freq_hidden)
        output = self.output(encoded.reshape(encoded.shape[0], self.input_window * self.d_model))
        if not self.residual:
            return output
        return x[:, -1:, 0].expand(-1, output.shape[1]) + output


class CausalConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, padding=self.padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.conv(x)
        if self.padding == 0:
            return output
        return output[:, :, : -self.padding]


class TCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(channels, kernel_size, dilation)
        self.activation = nn.GELU()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        hidden = self.activation(self.conv1(x))
        hidden = self.activation(self.conv2(hidden))
        hidden = (hidden + residual).transpose(1, 2)
        return self.norm(hidden).transpose(1, 2)


class TCNFrequencyRevINForecaster(nn.Module):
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
        self.revin_eps = 1e-5
        self.input_projection = nn.Conv1d(feature_count, d_model, kernel_size=1)
        self.tcn = nn.Sequential(
            TCNBlock(d_model, kernel_size=3, dilation=1),
            TCNBlock(d_model, kernel_size=3, dilation=2),
            TCNBlock(d_model, kernel_size=3, dilation=4),
            TCNBlock(d_model, kernel_size=3, dilation=8),
        )
        self.band_scale = nn.Parameter(
            torch.stack(
                [
                    torch.ones(d_model),
                    torch.ones(d_model),
                    torch.full((d_model,), 0.35),
                ]
            )
        )
        self.band_gate = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, 3 * d_model),
        )
        self.freq_norm = nn.LayerNorm(d_model)
        self.freq_lambda = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        self.output = nn.Sequential(
            nn.Linear(input_window * d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, horizon),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.input_projection.weight)
        nn.init.zeros_(self.input_projection.bias)
        for module in self.modules():
            if isinstance(module, CausalConv1d):
                nn.init.xavier_uniform_(module.conv.weight)
                nn.init.zeros_(module.conv.bias)
        for layer in self.band_gate:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        final_gate = self.band_gate[-1]
        if isinstance(final_gate, nn.Linear):
            with torch.no_grad():
                final_gate.bias.copy_(
                    torch.cat(
                        [
                            torch.ones(self.d_model),
                            torch.ones(self.d_model),
                            -torch.ones(self.d_model),
                        ]
                    )
                )
        for layer in self.output:
            if isinstance(layer, nn.Linear):
                if layer is self.output[-1]:
                    nn.init.zeros_(layer.weight)
                    nn.init.zeros_(layer.bias)
                else:
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def revin_norm(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.revin_eps)
        return (x - mean) / std, mean[:, :, 0], std[:, :, 0]

    def frequency_band_ffn(self, local: torch.Tensor) -> torch.Tensor:
        freq = torch.fft.rfft(local, n=self.input_window, dim=1, norm="ortho")
        bins = freq.shape[1]
        low_end = max(2, bins // 6)
        mid_end = max(low_end + 1, (bins * 2) // 3)
        band_slices = [slice(0, low_end), slice(low_end, mid_end), slice(mid_end, bins)]
        gates = torch.sigmoid(self.band_gate(local.mean(dim=1))).reshape(local.shape[0], 3, 1, self.d_model)
        multipliers = gates * self.band_scale.unsqueeze(0).unsqueeze(2)
        enhanced = torch.cat(
            [freq[:, band_slice, :] * multipliers[:, idx, :, :] for idx, band_slice in enumerate(band_slices)],
            dim=1,
        )
        restored = torch.fft.irfft(enhanced, n=self.input_window, dim=1, norm="ortho")
        return self.freq_norm(restored)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm, target_mean, target_std = self.revin_norm(x)
        projected = self.input_projection(x_norm.transpose(1, 2))
        local = self.tcn(projected).transpose(1, 2)
        freq_enhanced = self.frequency_band_ffn(local)
        fused = local + self.freq_lambda * freq_enhanced
        pred_norm = self.output(fused.reshape(fused.shape[0], self.input_window * self.d_model))
        return pred_norm * target_std + target_mean


class LSTMFrequencyRevINForecaster(nn.Module):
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
        self.revin_eps = 1e-5
        self.input_projection = nn.Linear(feature_count, d_model)
        self.lstm = nn.LSTM(d_model, d_model, num_layers=1, batch_first=True)
        self.band_scale = nn.Parameter(
            torch.stack(
                [
                    torch.ones(d_model),
                    torch.ones(d_model),
                    torch.full((d_model,), 0.35),
                ]
            )
        )
        self.band_gate = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, 3 * d_model),
        )
        self.freq_norm = nn.LayerNorm(d_model)
        self.freq_lambda = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        self.output = nn.Sequential(
            nn.Linear(input_window * d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, horizon),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.input_projection.weight)
        nn.init.zeros_(self.input_projection.bias)
        for name, parameter in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(parameter)
            elif "bias" in name:
                nn.init.zeros_(parameter)
        for layer in self.band_gate:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        final_gate = self.band_gate[-1]
        if isinstance(final_gate, nn.Linear):
            with torch.no_grad():
                final_gate.bias.copy_(
                    torch.cat(
                        [
                            torch.ones(self.d_model),
                            torch.ones(self.d_model),
                            -torch.ones(self.d_model),
                        ]
                    )
                )
        for layer in self.output:
            if isinstance(layer, nn.Linear):
                if layer is self.output[-1]:
                    nn.init.zeros_(layer.weight)
                    nn.init.zeros_(layer.bias)
                else:
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def revin_norm(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.revin_eps)
        return (x - mean) / std, mean[:, :, 0], std[:, :, 0]

    def frequency_band_ffn(self, local: torch.Tensor) -> torch.Tensor:
        freq = torch.fft.rfft(local, n=self.input_window, dim=1, norm="ortho")
        bins = freq.shape[1]
        low_end = max(2, bins // 6)
        mid_end = max(low_end + 1, (bins * 2) // 3)
        band_slices = [slice(0, low_end), slice(low_end, mid_end), slice(mid_end, bins)]
        gates = torch.sigmoid(self.band_gate(local.mean(dim=1))).reshape(local.shape[0], 3, 1, self.d_model)
        multipliers = gates * self.band_scale.unsqueeze(0).unsqueeze(2)
        enhanced = torch.cat(
            [freq[:, band_slice, :] * multipliers[:, idx, :, :] for idx, band_slice in enumerate(band_slices)],
            dim=1,
        )
        restored = torch.fft.irfft(enhanced, n=self.input_window, dim=1, norm="ortho")
        return self.freq_norm(restored)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm, target_mean, target_std = self.revin_norm(x)
        projected = self.input_projection(x_norm)
        local, _ = self.lstm(projected)
        freq_enhanced = self.frequency_band_ffn(local)
        fused = local + self.freq_lambda * freq_enhanced
        pred_norm = self.output(fused.reshape(fused.shape[0], self.input_window * self.d_model))
        return pred_norm * target_std + target_mean


class FDDANetForecaster(nn.Module):
    """Dynamic attention forecaster with FFT features and time-domain attention."""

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
            self.output,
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

    def self_attention(self, hidden: torch.Tensor) -> torch.Tensor:
        query = self.q_projection(hidden)
        key = self.k_projection(hidden)
        value = self.v_projection(hidden)
        scores = torch.matmul(query, key.transpose(1, 2)) * self.scale
        weights = torch.softmax(scores, dim=-1)
        attended = torch.matmul(weights, value)
        return self.attn_norm(self.attn_output(attended))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.input_projection(x)
        time_hidden, _ = self.time_encoder(projected)
        h_time = self.time_norm(time_hidden)
        h_freq = self.frequency_branch(projected)
        h_attn = self.self_attention(h_time)

        gate_input = torch.cat([x.mean(dim=1), x[:, -1, :]], dim=-1)
        weights = torch.softmax(self.gate(gate_input), dim=-1).unsqueeze(1).unsqueeze(-1)
        fused = weights[:, :, 0] * h_time + weights[:, :, 1] * h_freq + weights[:, :, 2] * h_attn
        fused = self.fusion_norm(fused)
        return self.output(fused.reshape(fused.shape[0], self.input_window * self.d_model))


class TargetLinearForecaster(nn.Module):
    def __init__(self, input_window: int, horizon: int, residual: bool = False) -> None:
        super().__init__()
        self.residual = residual
        self.output = nn.Linear(input_window, horizon)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.residual:
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)
        else:
            nn.init.xavier_uniform_(self.output.weight)
            nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target = x[:, :, 0]
        if not self.residual:
            return self.output(target)
        last_value = target[:, -1:].expand(-1, self.output.out_features)
        return last_value + self.output(target - target[:, -1:])


class MultivariateNLinearForecaster(nn.Module):
    def __init__(self, input_window: int, feature_count: int, horizon: int) -> None:
        super().__init__()
        self.input_window = input_window
        self.feature_count = feature_count
        self.output = nn.Linear(input_window * feature_count, horizon)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target = x[:, :, 0]
        last_value = target[:, -1:].expand(-1, self.output.out_features)
        centered = x - x[:, -1:, :]
        return last_value + self.output(centered.reshape(centered.shape[0], self.input_window * self.feature_count))


class DynamicAblationForecaster(nn.Module):
    def __init__(
        self,
        input_window: int,
        feature_count: int,
        horizon: int,
        d_model: int,
        d_ff: int,
        include_freq: bool = False,
        include_attn: bool = False,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.input_window = input_window
        self.d_model = d_model
        self.include_freq = include_freq
        self.include_attn = include_attn
        self.residual = residual
        self.scale = d_model**-0.5
        branch_count = 1 + int(include_freq) + int(include_attn)
        freq_bins = input_window // 2 + 1

        self.input_projection = nn.Linear(feature_count, d_model)
        self.time_encoder = nn.LSTM(d_model, d_model, num_layers=1, batch_first=True)
        self.time_norm = nn.LayerNorm(d_model)
        self.activation = nn.GELU()

        if include_freq:
            self.freq_real = nn.Parameter(torch.ones(freq_bins, d_model))
            self.freq_imag = nn.Parameter(torch.zeros(freq_bins, d_model))
            self.freq_norm = nn.LayerNorm(d_model)
        if include_attn:
            self.q_projection = nn.Linear(d_model, d_model)
            self.k_projection = nn.Linear(d_model, d_model)
            self.v_projection = nn.Linear(d_model, d_model)
            self.attn_output = nn.Linear(d_model, d_model)
            self.attn_norm = nn.LayerNorm(d_model)
        if branch_count > 1:
            self.gate = nn.Sequential(
                nn.Linear(feature_count * 2, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, branch_count),
            )
            self.fusion_norm = nn.LayerNorm(d_model)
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
        linear_layers = [self.output]
        if self.include_attn:
            linear_layers.extend([self.q_projection, self.k_projection, self.v_projection, self.attn_output])
        if hasattr(self, "gate"):
            linear_layers.extend(layer for layer in self.gate if isinstance(layer, nn.Linear))
        for layer in linear_layers:
            if self.residual and layer is self.output:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
            else:
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        if self.include_freq:
            nn.init.ones_(self.freq_real)
            nn.init.zeros_(self.freq_imag)

    def frequency_branch(self, projected: torch.Tensor) -> torch.Tensor:
        freq = torch.fft.rfft(projected, n=self.input_window, dim=1, norm="ortho")
        spectral_filter = torch.complex(self.freq_real, self.freq_imag).unsqueeze(0)
        hidden = torch.fft.irfft(freq * spectral_filter, n=self.input_window, dim=1, norm="ortho")
        return self.freq_norm(self.activation(hidden))

    def self_attention(self, hidden: torch.Tensor) -> torch.Tensor:
        query = self.q_projection(hidden)
        key = self.k_projection(hidden)
        value = self.v_projection(hidden)
        scores = torch.matmul(query, key.transpose(1, 2)) * self.scale
        weights = torch.softmax(scores, dim=-1)
        attended = torch.matmul(weights, value)
        return self.attn_norm(self.attn_output(attended))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.input_projection(x)
        time_hidden, _ = self.time_encoder(projected)
        branches = [self.time_norm(time_hidden)]
        if self.include_freq:
            branches.append(self.frequency_branch(projected))
        if self.include_attn:
            branches.append(self.self_attention(branches[0]))

        if len(branches) == 1:
            fused = branches[0]
        else:
            gate_input = torch.cat([x.mean(dim=1), x[:, -1, :]], dim=-1)
            weights = torch.softmax(self.gate(gate_input), dim=-1).unsqueeze(1).unsqueeze(-1)
            fused = sum(weights[:, :, idx] * branch for idx, branch in enumerate(branches))
            fused = self.fusion_norm(fused)
        output = self.output(fused.reshape(fused.shape[0], self.input_window * self.d_model))
        if not self.residual:
            return output
        last_value = x[:, -1:, 0].expand(-1, output.shape[1])
        return last_value + output


def build_model(model_name: str, config: dict, feature_count: int, horizon: int) -> nn.Module:
    input_window = int(config["inputWindow"])
    model_size = config["modelSize"]
    if model_name == "lstm":
        return LSTMForecaster(input_window, feature_count, horizon, int(model_size["lstmUnits"]))
    lstm_variants = {
        "lstm_32": (32, 1),
        "lstm_64": (64, 1),
        "lstm_2x32": (32, 2),
        "lstm_2x64": (64, 2),
    }
    if model_name in lstm_variants:
        units, num_layers = lstm_variants[model_name]
        return LSTMForecaster(input_window, feature_count, horizon, units, num_layers)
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
    if model_name == "fd_da_net":
        return FDDANetForecaster(
            input_window,
            feature_count,
            horizon,
            int(model_size["dModel"]),
            int(model_size["dFF"]),
        )
    if model_name == "tcn_freq_revin":
        return TCNFrequencyRevINForecaster(
            input_window,
            feature_count,
            horizon,
            int(model_size["dModel"]),
            int(model_size["dFF"]),
        )
    if model_name == "lstm_freq_revin":
        return LSTMFrequencyRevINForecaster(
            input_window,
            feature_count,
            horizon,
            int(model_size["dModel"]),
            int(model_size["dFF"]),
        )
    cnn_improved_variants = {
        "cnn_transformer_freq": dict(include_freq=True, residual=False),
        "cnn_transformer_residual": dict(include_freq=False, residual=True),
        "cnn_transformer_freq_residual": dict(include_freq=True, residual=True),
    }
    if model_name in cnn_improved_variants:
        return CNNTransformerImprovedForecaster(
            input_window,
            feature_count,
            horizon,
            int(model_size["dModel"]),
            int(model_size["dFF"]),
            int(model_size["convKernel"]),
            **cnn_improved_variants[model_name],
        )
    if model_name == "target_linear":
        return TargetLinearForecaster(input_window, horizon, residual=False)
    if model_name == "target_nlinear":
        return TargetLinearForecaster(input_window, horizon, residual=True)
    if model_name == "multivar_nlinear":
        return MultivariateNLinearForecaster(input_window, feature_count, horizon)
    dynamic_variants = {
        "improved_time": dict(include_freq=False, include_attn=False, residual=False),
        "improved_time_residual": dict(include_freq=False, include_attn=False, residual=True),
        "improved_time_residual_fft": dict(include_freq=True, include_attn=False, residual=True),
        "improved_time_residual_attn": dict(include_freq=False, include_attn=True, residual=True),
        "improved_full_residual": dict(include_freq=True, include_attn=True, residual=True),
    }
    if model_name in dynamic_variants:
        return DynamicAblationForecaster(
            input_window,
            feature_count,
            horizon,
            int(model_size["dModel"]),
            int(model_size["dFF"]),
            **dynamic_variants[model_name],
        )
    raise ValueError(f"Unknown model: {model_name}")

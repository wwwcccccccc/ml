LSTM + RevIN + band frequency FFN rerun
======================================

This directory contains the rerun where the repair modules were added on top
of the LSTM time branch.

Model key:

- `lstm_freq_revin`

Architecture:

- RevIN-style per-sample normalization inside the model.
- LSTM time branch retained as the local temporal extractor.
- Frequency-domain FFN over the LSTM hidden states.
- Low/mid/high frequency band split with learnable scale and sigmoid gates.
- Residual fusion `H_final = H_lstm + lambda * H_freq`.
- Warm-up + cosine learning-rate schedule.
- MSE plus frequency magnitude auxiliary loss during training.

Experiment setup:

- `input_window = 90`
- `horizons = [90, 365]`
- `seeds = [7, 11, 13, 17, 19]`
- max 100 epochs with validation-loss early stopping
- train-only MinMax scaling

Normalized comparison summary:

| Model | Horizon | Normalized MSE mean±std | Normalized MAE mean±std |
|---|---:|---:|---:|
| LSTM baseline | 90 | 0.015766 ± 0.000648 | 0.092559 ± 0.002877 |
| LSTM + RevIN + frequency FFN | 90 | 0.016873 ± 0.001072 | 0.098300 ± 0.005042 |
| LSTM baseline | 365 | 0.015204 ± 0.000099 | 0.090675 ± 0.000386 |
| LSTM + RevIN + frequency FFN | 365 | 0.016025 ± 0.000724 | 0.095453 ± 0.002652 |

Conclusion:

The LSTM-based repaired model improves over Transformer and the previous
CNN/TCN frequency variants on 365-day prediction, but it still does not beat
the original LSTM baseline on normalized MSE or normalized MAE.

Primary files:

- `metrics_runs.csv`: 10 per-seed runs.
- `metrics_summary.csv`: mean/std summary for the LSTM repaired model.
- `comparison_with_baselines.csv`: comparison against LSTM, Transformer, and
  previous best CNN/TCN improvement results.
- `figures/`: prediction curves and normalized metric comparison charts.

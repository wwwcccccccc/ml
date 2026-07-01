RevIN + TCN + band frequency FFN rerun
=====================================

This directory contains the rerun based on the architecture repair plan:

- RevIN-style per-sample normalization inside the model.
- Dilated causal TCN as the local temporal extractor.
- Frequency-domain FFN over the TCN features.
- Low/mid/high frequency band split with learnable scale and sigmoid gates.
- Residual fusion `H_final = H_local + lambda * H_freq`.
- Warm-up + cosine learning-rate schedule for this model.
- MSE plus frequency magnitude auxiliary loss during training.

Model key:

- `tcn_freq_revin`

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
| TCN + RevIN + frequency FFN | 90 | 0.016567 ± 0.000821 | 0.096784 ± 0.002585 |
| LSTM baseline | 365 | 0.015204 ± 0.000099 | 0.090675 ± 0.000386 |
| TCN + RevIN + frequency FFN | 365 | 0.017697 ± 0.001244 | 0.102688 ± 0.005065 |

Conclusion:

The repaired architecture is more stable than the earlier frequency-attention
models and improves over Transformer on 90-day prediction. It still does not
beat the LSTM baseline on normalized MSE or normalized MAE.

Primary files:

- `metrics_runs.csv`: 10 per-seed runs.
- `metrics_summary.csv`: mean/std summary for the repaired model.
- `comparison_with_baselines.csv`: comparison against LSTM, Transformer, and
  the best CNN-Transformer improvement.
- `figures/`: prediction curves and normalized metric comparison charts.

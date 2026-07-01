CNN-Transformer improvement search
==================================

This directory contains the rerun where the improvement ideas were applied on
top of CNN-Transformer instead of replacing CNN-Transformer.

All metrics below are computed on the MinMax-normalized test target.

Variants
--------

- `cnn_transformer`: restored CNN-Transformer baseline.
- `cnn_transformer_freq`: CNN-Transformer plus an FFT spectral branch gated with
  the Transformer encoded features.
- `cnn_transformer_residual`: CNN-Transformer plus a last-target residual skip.
- `cnn_transformer_freq_residual`: CNN-Transformer plus both FFT spectral branch
  and last-target residual skip.

Best normalized results
-----------------------

| Model | Horizon | Normalized MSE mean±std | Normalized MAE mean±std |
|---|---:|---:|---:|
| LSTM baseline | 90 | 0.015766 ± 0.000648 | 0.092559 ± 0.002877 |
| CNN-Transformer + FFT + residual | 90 | 0.018928 ± 0.003004 | 0.103738 ± 0.009301 |
| LSTM baseline | 365 | 0.015204 ± 0.000099 | 0.090675 ± 0.000386 |
| CNN-Transformer + FFT + residual | 365 | 0.016848 ± 0.001021 | 0.097993 ± 0.003876 |

Conclusion
----------

`cnn_transformer_freq_residual` is the best CNN-Transformer-based variant in
this run. It improves over the plain CNN-Transformer and Transformer baselines
on both forecast horizons, but it still does not beat the LSTM baseline on
normalized MSE or normalized MAE.

Primary files
-------------

- `metrics_runs.csv`: 40 per-seed runs.
- `metrics_summary.csv`: mean/std summary for the 4 CNN-Transformer variants.
- `comparison_with_lstm_transformer.csv`: comparison against the LSTM and
  Transformer baselines from the main result directory.
- `predictions/`: representative seed-7 test/train prediction JSON files.

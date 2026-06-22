# MinMax Without Early Stopping

This directory contains a separate rerun that does not overwrite the main MinMax + early-stopping results.

- Scaler: train-only MinMax, feature range `[0, 1]`
- Epochs: exactly 100 for every run
- Early stopping: disabled
- Model selection: final epoch weights; best validation weights are not restored
- Models: LSTM, Transformer, CNN-Transformer
- Horizons: 90 and 365 days
- Seeds: 7, 11, 13, 17, 19
- Total training: 30 runs and 3000 epochs

Outputs:

- `metrics_runs.csv`: 30 run-level results
- `metrics_summary.csv` / `.json`: six mean/std rows
- Normalized test MSE/MAE columns are computed on the `[0, 1]` target scale
- `comparison_with_early_stopping.csv`: comparison against the main early-stopping results
- `predictions/`: representative seed7 test and training predictions
- `figures/`: test, training, and MSE comparison figures

Reproduce with:

```bash
python -m py_src.train --disable-early-stopping --output-dir results/minmax_no_early_stopping
python -m py_src.plot --results-dir results/minmax_no_early_stopping
```

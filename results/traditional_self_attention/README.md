Traditional self-attention improved model rerun
=============================================

This directory contains the rerun requested after replacing the improved
model's frequency-domain self-attention branch with traditional time-domain
scaled dot-product self-attention.

Model key:

- `fd_da_net`

Architecture used in this rerun:

- LSTM time branch
- FFT spectral feature branch
- traditional self-attention branch using `softmax(QK^T / sqrt(d))V`
- dynamic softmax gating fusion over the three branches
- direct linear multi-step output

The run keeps the existing experiment setup:

- `input_window = 90`
- `horizons = [90, 365]`
- `seeds = [7, 11, 13, 17, 19]`
- max `100` epochs per run
- validation-loss early stopping
- train-only MinMax scaling

Primary files:

- `metrics_runs.csv`: 10 per-seed runs
- `metrics_summary.csv`: mean/std summary for 90-day and 365-day horizons
- `predictions/`: representative seed-7 prediction JSON files
- `figures/`: prediction and metric comparison figures for this rerun

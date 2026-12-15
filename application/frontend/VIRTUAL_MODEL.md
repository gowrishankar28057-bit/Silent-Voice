# NeuroTwin virtual signal model

The model detects a programmed burst in simulated waveforms. The region and nerve
in the alert come from the selected hammer target. The model score describes the
synthetic burst task and has no clinical interpretation.

## Signal path and decision

The server creates a 64-sample window in arbitrary units. The stimulus generator
adds a Gaussian-windowed sinusoid to background signals. The baseline generator
omits that burst. The virtual amplifier applies
`x[i] = clip(4 × raw[i], −1, 1)`.

Two valid one-dimensional convolutions compute `h₁ = ReLU(Conv₇(x))` and
`h₂ = ReLU(Conv₅(h₁))`. Each layer produces six channels. The classifier
concatenates the time-axis maximum and mean of each final channel into a
12-value vector `z`. Its score is `sigmoid(w · z + b)`. A score at or above
0.50 triggers the simulated caregiver alert. The previous peak rule used
`max(abs(x)) ≥ 0.45`.

## Training and evaluation

Training used 12,000 balanced synthetic windows with randomized drift, noise,
oscillatory interference, short artifacts, and burst characteristics. Checkpoint
selection used 2,000 separately seeded validation windows and binary
cross-entropy. Both 3,000-window test sets used seeds excluded from training and
checkpoint selection. The shifted set extends the burst period and noise ranges.

| Synthetic test set | Method | True positive | True negative | False positive | False negative |
|---|---|---:|---:|---:|---:|
| Held-out | CNN | 1,494 | 1,499 | 1 | 6 |
| Held-out | Peak rule | 1,489 | 1,121 | 379 | 11 |
| Shifted | CNN | 1,479 | 1,487 | 13 | 21 |
| Shifted | Peak rule | 1,490 | 1,050 | 450 | 10 |

The shifted set exposed additional missed bursts for the CNN. All splits use
the same synthetic signal family. Validation with recorded spinal signals and
generalization to patient observations remain open.

The Windows launch command `py application/frontend/serve.py` loads the checked-in
JSON weights with the Python standard library. To reproduce training with
PyTorch installed, run `py application/frontend/train_virtual_model.py`. Use
`--output` to save a new checkpoint elsewhere. The trainer checks score parity
between PyTorch and the portable runtime on 100 windows per test set.

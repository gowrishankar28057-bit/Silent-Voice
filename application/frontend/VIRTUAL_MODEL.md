# NeuroTwin virtual signal model

The model detects a programmed burst in simulated waveforms. The region and nerve
in the alert come from the selected hammer target. The model score describes the
synthetic burst task and has no clinical interpretation.

## Start and rehearse

With PyTorch installed in the selected Python environment, run this from the
repository root:

```powershell
py -3.14 application/frontend/run_neurotwin.py
```

The launcher creates the local synthetic checkpoint on the first run if
needed, starts both loopback services, verifies quiet baseline and positive
stimulus through the frontend bridge, and opens the browser. It expects ports
5173 and 8001 to be free. Ctrl+C stops the processes started by this launcher.
The optional live backend retains its own port 8000.

After a hammer strike, choose **Processing → Run full rehearsal**. The monitor
checks the baseline first and then runs the stimulus. If the baseline returns
an event, or if either stage cannot produce a decision from the same model,
the rehearsal stops without issuing a caregiver alert. Results preserves both
scores for a completed run. The alert and all scores remain synthetic.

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

## NSTF loopback handoff

Each virtual signal run also submits a separate, synthetic NSTF replay through
`POST /api/spinal/replay`. The frontend server calls `POST /api/spinal/infer`
on the configured loopback backend port. Both requests are read-only with
respect to the research backend's observation state.

The packet uses schema `neurotwin.spinal.replay.v1`. It includes a unique
`event_id`, `source: synthetic`, `scenario`, `signal_stage: simulated_calibrated`,
`units: uV`, `sampling_rate_hz: 1000`, `window_start_ms: -200`, ordered
`SIM_ESG_01` through `SIM_ESG_37` channels, and a `tensor` shaped
`[1, 37, 500]`. These channel names identify simulated inputs only. The
selected virtual region remains in the frontend, outside the model inputs.

The backend reply must echo `schema_version`, `event_id`, and `source`.
It returns `status: unavailable` or `status: abstained` for a withheld score.
A reply with `status: available` must also include a `model_version` and a
finite `response_score` between zero and one. The replay score appears separately from the
64-sample demonstration CNN. A replay can drive the simulated alert if the
matching reply also includes a boolean `event_detected` and numeric
`decision_threshold` consistent with the score.

## Standalone NSTF service

The NSTF research service implements the spatial projection, three temporal
convolution branches, temporal pooling, GRU, attention, and binary head. It
accepts full, ordered, synthetic replay windows and applies the saved
per-channel training mean and scale. It rejects incompatible metadata and
invalid samples. A flat channel causes abstention. The synthetic NSTF service
returns a decision using a 0.50 cutoff, which controls the simulator alert when
available. The local demo CNN drives the alert when the service or checkpoint
is unavailable. If the NSTF service explicitly abstains, rejects the replay,
returns an incompatible reply, or provides only a score, the run displays its
status and issues no alert. No live multimodal observation enters this policy.

From the repository root, with CPU PyTorch installed in the Python
environment, train and start the service:

```powershell
py application/frontend/train_nstf.py
py application/frontend/nstf_service.py
```

The trainer saves the weights under the git-ignored `local_data/` directory. In
a second terminal, start the frontend with a separate port for NSTF:

```powershell
py application/frontend/serve.py --spinal-port 8001
```

The ordinary live multimodal bridge continues to use its own backend port.
The NSTF service defaults to loopback port 8001. Use `--checkpoint` to select
another locally generated checkpoint. The service reports unavailable when
that checkpoint is missing.

The six-epoch CPU run trained on 512 generated windows, selected a checkpoint
using 128 validation windows, and classified 192/192 windows in each of two
separately seeded synthetic test sets. The second test set used wider burst
periods and more noise. The model has 23,218 parameters. All sets use the same
generator family. No recorded spinal dataset was used.

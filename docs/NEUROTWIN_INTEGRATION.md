# NeuroTwin integration — digital twin → NSTF-Net

Software simulation only. **No circuit is connected to a person.** The virtual
hardware is not a physically validated medical acquisition device.

## Workflow

```
virtual hammer (region select, visualization metadata)
  → S1 simulate ESG window  x = S + C + M + N   (labelled synthetic, or authorized recorded)
  → S2 amplifier + ADC       V = G·x + offset ; quantize; saturation flagged
  → S3 reconstruct           x_hat = (V_ADC − offset)/G   (V→µV once)
  → tensor  [37 × 500] @ 1 kHz, calibrated µV
  → NSTF-Net (or 'unavailable')
  → spinal record → demo monitor → voice + explanation
```

Implemented in `spinal/signal_processing/simulate.py` (acquisition + amplifier/ADC
roundtrip), `spinal/inference/adapter.py` (`spinal_infer`, hard tensor validation),
and `application/backend/replay.py` (`SpinalReplay`, the UI driver).

## Modes (separated)

1. **Synthetic virtual stimulation** — labelled `evoked` / `control` windows. Default.
2. **Authorized recorded ESG replay** — same path with `source="recorded"`; feed real
   authorized windows (not bundled; see DATASET_MANIFEST).
3. **Live acquisition** — only with compatible, medically-safe equipment and
   validation. **Not available**; not implemented as live hardware.

## Real tensor, not hard-coded

The **reconstructed** tensor is what is fed to NSTF-Net, so a changed input provably
changes the output. The replay UI shows the raw µV, amplified V and reconstructed µV
stages, the ADC summary (raw RMS, amplified RMS, saturated fraction, reconstruction
error), the tensor shape `[37, 500]`, the model state, the score (or `unavailable`),
quality, event id, trial id and provenance. Verified in-browser: `evoked` and
`control` windows produce **different** band features; reconstruction error ≈ 3×10⁻⁵ µV.

## Region is visualization metadata

The hammer-selected region (e.g. schematic C7 / hand-region) is an **animation
coordinate**, shown as `region_label`. It is **not** used as a shortcut for the
network's prediction and is **not** model-localized anatomy.

## Provenance & segregation

Every window carries `source` (`simulated` / `recorded`) and is **never relabelled
measured/live**. Simulated spinal evidence is never fused into a live patient
assessment (enforced by `multimodal.fusion.eligible_modalities`).

## Latency (measured, CPU, B=1)

| Stage | p50 | p95 |
| --- | --- | --- |
| NSTF-Net forward | 5.9 ms | 6.8 ms |
| Full replay step (simulate+ADC+NSTF+record) | 10.8 ms | 12.1 ms |

## Vishal's virtual hardware files

Not assumed present. If supplied, inspect the NPZ/manifest/`dl_adapter.py`/`server.py`
and map to this contract (named ESG channels only; ECG/EMG auxiliary; verify the
37×500 schema or add a versioned explicit mapping). The adapter already validates
dims, channel order, NaN/inf, saturation and provenance before inference.

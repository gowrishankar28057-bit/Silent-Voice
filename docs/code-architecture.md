# SilentVoice — modular project structure

Status: scaffold only. The existing README files are preserved unchanged. Each module will receive actual source and permitted evidence only after local testing.

```text
01_Face/
    mathematics/
    preprocessing/
    models/
    training/
    inference/
    validation/
02_Body/
    mathematics/
    preprocessing/
    models/
    training/
    inference/
    validation/
03_Sound/
    mathematics/
    preprocessing/
    models/
    training/
    inference/
    validation/
04_Spinal/
    mathematics/
    signal_processing/
    models/
    training/
    inference/
    validation/
05_Hardware/
    digital_hardware/
    signal_acquisition/
    interfaces/
    validation/
06_Multimodal_DL/
    feature_alignment/
    adaptive_attention/
    fusion_model/
    training/
    inference/
07_Final_Application/
    digital_twin/
    dashboard/
    backend/
    frontend/
    api/
08_System_Validation/
    integration_tests/
    benchmark_results/
    research_reports/
```

## Development order

1. Face: Codex imports existing facial work, verifies training and previews webcam with the owner; commit and push Face separately.
2. Body: owner supplies existing local body work and approximately 30 GB local dataset to Codex where permitted. Inspect, preserve baseline, implement approved formula changes, validate and preview, then commit Body separately.
3. Sound: develop, train, test and commit independently.
4. Spinal: owner develops the paraspinal DL formula; Vishal develops the signal/hardware contribution independently. Integrate only after reviewing both.
5. Hardware: record signal interfaces, digital simulation and safe acquisition constraints.
6. Multimodal DL: align timestamps and feature dimensions; distinguish unavailable, live, recorded and simulated inputs. Learned fusion requires synchronized data and compatible labels.
7. Final application: interactive anatomical digital twin visualization and dashboard, with live modalities, signal plots, quality and status.
8. System validation and final reviewed release.

Existing model_weights/README.md and training/datasets/README.md remain at their original paths solely to preserve them. The README-linked neuroscience illustrations and supporting documents remain. Source code should now follow the numbered directories above.

No raw biomedical data, personal recordings, credentials or unapproved weights may be committed to this public repository. Keep them in local storage outside the repository where possible. All reported model performance must be backed by actual tests. No clinical reliability is claimed.

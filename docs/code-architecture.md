# SilentVoice — Software Architecture

## Scope

SilentVoice is a research prototype for multimodal pain-associated behavior assessment. It uses existing cameras and microphones, with software-defined sensing, recorded data and explicitly simulated biosignals. No dedicated wearable, electrode, ESP32 or external patient-connected acquisition device is required for the planned digital demonstration. Camera and microphone are still physical sensors. A simulated or inferred biosignal is not a measured patient biosignal. Clinical reliability is unestablished.

## Repository layout

```text
face/
    mathematics/
    preprocessing/
    models/
    training/
    inference/
    validation/
body/
    mathematics/
    preprocessing/
    models/
    training/
    inference/
    validation/
sound/
    mathematics/
    preprocessing/
    models/
    training/
    inference/
    validation/
spinal/
    mathematics/
    signal_processing/
    models/
    training/
    inference/
    validation/
virtual_hardware/
    simulation/
    replay/
    interfaces/
    validation/
multimodal/
    synchronization/
    fusion/
    training/
    inference/
application/
    backend/
    frontend/
    digital_twin/
    dashboard/
tests/
    integration/
    end_to_end/
    benchmarks/
docs/
README.md
LICENSE
.gitignore
.env.example
```

The existing README files at the root, model_weights/ and training/datasets/ are retained unchanged. The latter two paths are legacy documentation-only paths, not new implementation locations. Existing README-linked illustrations and documents remain intact.

## Module boundaries

| Module | Responsibility |
| --- | --- |
| face | Facial action-unit extraction, Hybrid ARPT research, temporal expression inference |
| body | Pose tracking, kinematics, movement analysis and model evaluation |
| sound | Audio feature extraction and pain-associated vocal event analysis |
| spinal | Paraspinal signal research, mathematical modeling and inference from appropriately labeled data |
| virtual_hardware | Software-defined signal sources, deterministic simulation, authorized recording replay and typed signal interfaces; no physical device drivers |
| multimodal | Synchronization, feature alignment, missing-modality handling and validated fusion |
| application | Backend services, frontend, interactive anatomical digital twin and monitoring dashboard |
| tests | Cross-module, end-to-end and reproducible benchmark tests |

## Data flow

```mermaid
flowchart TD
    C["Camera"] --> F["Face"]
    C --> B["Body"]
    M["Microphone"] --> S["Sound"]
    R["Authorized replay / synthetic generator"] --> V["Virtual hardware"]
    V --> P["Paraspinal analysis"]
    F --> U["Synchronization and multimodal fusion"]
    B --> U
    S --> U
    P --> U
    U --> D["Digital twin"]
    U --> H["Monitoring dashboard"]
```

Virtual hardware is a logical input layer rather than a fifth independent evidence modality. Synthetic signals must be excluded from real-patient assessment. If a virtual signal is derived from camera or audio data, record its provenance and avoid double-counting that evidence in fusion. See [Data contracts](data-contract.md).

## Development and integration

1. Codex imports existing Face code into face/, verifies model and camera preview with the project owner, then commits Face separately.
2. The owner supplies existing Body work and local data (reported approximately 30 GB). Codex preserves the baseline, implements approved formula changes, evaluates and previews Body with the owner, then commits Body separately. Do not redownload existing data.
3. Develop and validate Sound after Body review.
4. The owner derives the Spinal DL formula; Vishal independently develops the virtual signal pipeline. Integrate his contribution into virtual_hardware/ and connect it to spinal/ after review.
5. Integrate validated modalities using synchronized inputs and compatible targets. Without appropriate data, label fusion as demonstration-only rather than a trained clinical model.
6. Build the digital twin and dashboard, test the complete system, and make a reviewed release.

All model code directories are currently scaffolding, not completed implementations. Each milestone must document actual evaluation, reproducible commands and limitations in the relevant module's validation/ directory. Keep README files unchanged. Work on one module at a time and preserve team contributions; no force pushes. The repository is public: no raw biomedical data, identifiable recordings, credentials or unauthorized weights. Store restricted data outside agent-accessible folders unless expressly authorized. A local webcam preview is a software test, not clinical validation.

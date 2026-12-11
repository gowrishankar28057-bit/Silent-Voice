# SilentVoice — Software Architecture Design Guide

**Team Mute Code · Level 0 · Proposed full-scale code structure**

> This public scaffold contains documentation and placeholders, not a working application. Proprietary sensing designs, training methods, algorithms, model artifacts and patient information must remain outside the public repository.

## Architecture decision

Use a modular monolith for the Python backend, a separate React/TypeScript frontend, a separate embedded-device runtime and offline training. Local processing is the intended deployment approach. This reduces initial distributed-system complexity and permits module-level testing. It does not automatically guarantee performance, privacy or fault tolerance.

```mermaid
flowchart TD
    A["Observation sources / synthetic replay"] --> B["Acquisition"]
    B --> C["Preprocessing and quality"]
    C --> D["Inference and evidence fusion"]
    D --> E["Decision and explanation"]
    X["Authorised context"] --> E
    E --> F["API and notification services"]
    F --> G["Caregiver interface"]
    E --> H["Event storage"]
    T["Offline training and independent evaluation"] -. "Approved versioned artifacts" .-> D
```

## Dependency boundaries

- Schemas and core configuration are shared foundations.
- Source adapters do not decide whether a patient is distressed.
- Preprocessing is separate from inference; live and training transforms must remain compatible.
- Model outputs do not directly trigger treatment. The decision layer handles uncertainty and notification policy.
- The API and frontend consume approved contracts rather than invoking training code.
- Database access is mediated by repositories; raw patient information is not public.
- Offline training does not mutate active inference models. Release artifacts only after review.
- Tests cover normal and degraded inputs. Hardware work starts with safe bench simulation.
- A public branch is not private. Keep unpublished work in a separate private repository.

## Directory and file responsibilities

### `backend/app/core/`

Shared application infrastructure. Centralises configuration and error reporting so other modules do not duplicate them.

| File | Why it exists |
| --- | --- |
| `__init__.py` | Marks this directory as an explicit Python package. |
| `config.py` | Loads and validates runtime settings from environment variables; does not store secrets. |
| `logging.py` | Configures application logging while avoiding sensitive patient information. |
| `exceptions.py` | Defines shared application errors and safe failure categories. |

### `backend/app/schemas/`

Defines typed contracts shared by the pipeline, API and storage. Agree on these before implementing models.

| File | Why it exists |
| --- | --- |
| `__init__.py` | Marks this directory as an explicit Python package. |
| `observation.py` | Describes timestamped input observations and availability/quality state. |
| `prediction.py` | Describes model outputs, supporting evidence and uncertainty. |
| `patient.py` | Describes the minimum authorised patient context; use synthetic identifiers during development. |
| `alert.py` | Describes notification events and their acknowledgement state. |

### `backend/app/acquisition/`

Boundary between physical or simulated sources and the application. Swapping a device should not require rewriting intelligence code.

| File | Why it exists |
| --- | --- |
| `__init__.py` | Marks this directory as an explicit Python package. |
| `camera.py` | Receives camera observations through a replaceable source interface. |
| `microphone.py` | Receives audio observations through a replaceable source interface. |
| `biosignal.py` | Receives experimental or replayed biosignal observations through a generic interface. |
| `synchronizer.py` | Coordinates observation timestamps, buffering and alignment; missing input is explicit. |

### `backend/app/preprocessing/`

Converts each input modality into model-compatible observations. Separating transforms enables independent tests and consistency with training.

| File | Why it exists |
| --- | --- |
| `__init__.py` | Marks this directory as an explicit Python package. |
| `image_processing.py` | Prepares facial image observations for inference. |
| `audio_processing.py` | Prepares acoustic observations for inference. |
| `motion_processing.py` | Prepares movement observations for inference. |
| `signal_processing.py` | Prepares research biosignal observations for inference; no proprietary method is published. |
| `quality_check.py` | Identifies unusable or missing input before downstream analysis. |

### `backend/app/intelligence/`

Runs trained models and combines available evidence. Keep inference separate from acquisition, alert policy and training.

| File | Why it exists |
| --- | --- |
| `__init__.py` | Marks this directory as an explicit Python package. |
| `facial_model.py` | Interface for facial expression inference. |
| `audio_model.py` | Interface for acoustic distress inference. |
| `motion_model.py` | Interface for movement-pattern inference. |
| `biosignal_model.py` | Research-stage interface for biosignal inference; no clinical localisation claim. |
| `model_loader.py` | Loads approved versioned model artifacts and checks compatibility. |
| `fusion.py` | Interface for combining available modality outputs and reporting uncertainty. |

### `backend/app/decision/`

Turns model evidence into assistive information and notification decisions. Policy changes need not require model retraining.

| File | Why it exists |
| --- | --- |
| `__init__.py` | Marks this directory as an explicit Python package. |
| `distress_assessment.py` | Produces an assistive assessment from model evidence and context. |
| `patient_context.py` | Provides relevant authorised context and handles unavailable context. |
| `confidence.py` | Represents uncertainty and input availability without assuming calibration. |
| `explanation.py` | Constructs evidence-grounded caregiver-facing explanations. |
| `alert_manager.py` | Manages notification decisions, lifecycle and duplicate alerts. |

### `backend/app/api/`

Transport boundary. The user interface calls APIs rather than importing model internals.

| File | Why it exists |
| --- | --- |
| `__init__.py` | Marks this directory as an explicit Python package. |
| `routes.py` | Defines REST endpoints for service health, authorised context and event access. |
| `websocket.py` | Publishes live monitoring and notification updates to authorised clients. |

### `backend/app/database/`

Separates persistence from the application and model logic; allows SQLite prototyping and a later storage replacement.

| File | Why it exists |
| --- | --- |
| `__init__.py` | Marks this directory as an explicit Python package. |
| `connection.py` | Manages database connections and transaction lifecycle. |
| `models.py` | Defines persistent storage records. |
| `repository.py` | Provides controlled storage and retrieval operations without embedding queries in models. |

### `backend/app/services/`

Coordinates the modules and manages end-to-end use cases.

| File | Why it exists |
| --- | --- |
| `__init__.py` | Marks this directory as an explicit Python package. |
| `pipeline.py` | Orchestrates acquisition, preparation, inference, assessment and event publication. |
| `notification.py` | Delivers approved notification events to output channels without making clinical decisions. |

### `frontend/src/components/`

Reusable UI pieces, separated from page navigation and business logic.

| File | Why it exists |
| --- | --- |
| `MonitorPanel.tsx` | Presents monitoring status and observations. |
| `AlertCard.tsx` | Presents evidence-based alerts and acknowledgement controls. |

### `frontend/src/pages/`

Composes interface components into caregiver-facing screens.

| File | Why it exists |
| --- | --- |
| `MonitorPage.tsx` | Composes the monitoring and notification interface. |
| `PatientContextPage.tsx` | Provides a controlled interface for relevant context; synthetic data only initially. |

### `frontend/src/hooks/`

Reusable React state and lifecycle logic.

| File | Why it exists |
| --- | --- |
| `useMonitoring.ts` | Manages live monitoring subscription state and disconnect handling. |

### `frontend/src/services/`

Transport adapters between the browser and backend.

| File | Why it exists |
| --- | --- |
| `api.ts` | REST request interface. |
| `websocket.ts` | Live event subscription interface. |

### `frontend/src/types/`

Shared frontend data types aligned with approved backend schemas.

| File | Why it exists |
| --- | --- |
| `monitoring.ts` | Defines frontend observation, monitoring and alert types. |

### `frontend/src/visualization/`

Separates visual rendering from prediction and clinical logic.

| File | Why it exists |
| --- | --- |
| `PatientView.tsx` | Displays a patient-oriented visual representation without inventing anatomical findings. |

### `frontend/src/assets/`

Contains approved public visual/audio resources only; no patient data.

| File | Why it exists |
| --- | --- |
| `README.md` | Explains permitted static assets and attribution. |

### `hardware/firmware/`

Embedded device code is a separate runtime from Python and React. Public directory is a placeholder only.

| File | Why it exists |
| --- | --- |
| `README.md` | Documents the boundary for approved firmware; unpublished electronics and firmware remain private. |

### `hardware/drivers/`

Hardware communication interfaces are separated from physical device design.

| File | Why it exists |
| --- | --- |
| `README.md` | Documents the boundary for replaceable device communication adapters. |

### `hardware/simulator/`

Allows software testing without connecting experimental electronics to people.

| File | Why it exists |
| --- | --- |
| `replay.py` | Placeholder for replaying synthetic or appropriately authorised observation streams. |

### `hardware/calibration/`

Bench verification is distinct from clinical testing.

| File | Why it exists |
| --- | --- |
| `README.md` | Reserves space for approved bench-test documentation; no human connection instructions. |

### `training/datasets/`

Dataset provenance and permissions are tracked separately from source code.

| File | Why it exists |
| --- | --- |
| `README.md` | Records dataset documentation rules; raw datasets are not committed. |

### `training/preprocessing/`

Offline preparation is distinct from live processing, but both must use compatible transforms.

| File | Why it exists |
| --- | --- |
| `prepare.py` | Placeholder for approved offline data preparation. |
| `split.py` | Placeholder for subject-wise partitioning before augmentation. |

### `training/models/`

Offline training entry points; not imported by the live application.

| File | Why it exists |
| --- | --- |
| `train_detection.py` | Placeholder for authorised detection-model training. |
| `train_explanation.py` | Placeholder for separate explanation-model adaptation. |

### `training/evaluation/`

Independent evaluation belongs outside optimisation and live inference.

| File | Why it exists |
| --- | --- |
| `evaluate.py` | Placeholder for held-out evaluation, uncertainty and error analysis. |

### `training/experiments/`

Tracks reproducible experiment metadata, without exposing unpublished methods.

| File | Why it exists |
| --- | --- |
| `README.md` | Documents approved experiment metadata and reporting boundaries. |

### `training/export/`

Separates model artifact creation from live artifact loading.

| File | Why it exists |
| --- | --- |
| `export_model.py` | Placeholder for versioned and approved model export. |

### `model_weights/`

Runtime model artifacts are external to Git.

| File | Why it exists |
| --- | --- |
| `README.md` | Explains artifact provenance, licensing, versioning and private storage; no actual weights. |

### `configs/`

Shared non-secret settings belong outside source code.

| File | Why it exists |
| --- | --- |
| `README.md` | Documents configuration conventions and separation of secret/local settings. |

### `scripts/`

Repeatable developer utilities are separated from production modules.

| File | Why it exists |
| --- | --- |
| `README.md` | Reserves space for approved setup, maintenance and synthetic-demo utilities. |

### `tests/unit/`

Tests isolated module behaviour and edge cases.

| File | Why it exists |
| --- | --- |
| `test_schemas.py` | Placeholder for contract and input-validation tests. |
| `test_preprocessing.py` | Placeholder for transform and quality-check tests. |
| `test_decision.py` | Placeholder for uncertainty, missing-input and alert policy tests. |

### `tests/integration/`

Tests the interfaces between independently developed modules.

| File | Why it exists |
| --- | --- |
| `test_pipeline.py` | Placeholder for synthetic end-to-end backend pipeline integration tests. |
| `test_api.py` | Placeholder for API and event contract integration tests. |

### `tests/end_to_end/`

Tests user-facing behaviour across components.

| File | Why it exists |
| --- | --- |
| `README.md` | Reserves space for synthetic dashboard and notification scenario tests. |

### Root and shared entry points

| File | Why it exists |
| --- | --- |
| `backend/app/__init__.py` | Defines the Python application package. |
| `backend/app/main.py` | Application entry point; starts the backend and manages resources once implemented. |
| `backend/requirements.txt` | Tracks backend dependencies and tested versions once selected. |
| `backend/README.md` | Explains backend scope and current implementation status. |
| `frontend/README.md` | Explains frontend scope and setup status. |
| `frontend/src/App.tsx` | Root React component and page composition. |
| `frontend/src/main.tsx` | Mounts the application into the browser after build tooling is configured. |
| `frontend/package.json` | Defines frontend package metadata; dependencies and scripts are deliberately pending. |
| `hardware/README.md` | Defines the hardware and safety boundary. |
| `training/README.md` | Explains the independent training environment. |
| `training/requirements.txt` | Separates offline training dependencies from lightweight runtime dependencies. |
| `tests/README.md` | Explains test levels and avoids implying that tests already pass. |
| `.env.example` | Public template for future non-secret environment variable names. |
| `docs/data-contract.md` | Records the interfaces that team members must agree on first. |
| `docs/validation.md` | Separates software verification, model evaluation and clinical validation. |
| `.gitignore` | Keeps generated files, credentials and local research artifacts out of ordinary commits. Not a substitute for a private repository or review. |
| `README.md` | Public project explanation and scientific context. |
| `LICENSE` | Existing licence for published materials. |
| `docs/code-architecture.md` | This engineering design guide. |
| `docs/vertebral-column.jpg` | Existing anatomical illustration. |
| `docs/spinal-cord-neuroscience.svg` | Existing conceptual neuroscience illustration. |

## Learning sequence

1. Git and VS Code; repository structure and Python/TypeScript foundations.
2. Core configuration and data contracts; learn types, validation and error handling.
3. Acquisition and synthetic replay; learn timestamps, queues and missing inputs.
4. Preprocessing; learn modality-specific representations and signal quality.
5. Inference interfaces and offline model development; learn training versus inference and independent evaluation.
6. Decision engine; learn uncertainty, contextual assessment and evidence-based explanations.
7. Storage and API; learn persistence, HTTP and event streaming.
8. Frontend; learn React components, state, live updates and accessible design.
9. Integration and testing; learn performance measurement and failure scenarios.
10. Research hardware and clinical studies remain gated by safety, appropriate approval and private implementation review.

At each step: explain the concepts, implement one small module, test it, and connect it to the next layer. Do not mistake a folder or placeholder for completed functionality.

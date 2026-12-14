# Data contracts

All modalities should provide a versioned observation record. This is a proposed integration contract, not an implemented API.

| Field | Meaning |
| --- | --- |
| schema_version | Contract version |
| modality | face, body, sound or spinal |
| timestamp_utc | Observation window end time (ISO 8601 UTC) |
| window_ms | Duration of observed window |
| source | live, recorded, simulated or derived |
| provenance | Non-identifying source lineage and upstream modality references |
| model_version | Version or checkpoint identifier |
| status | available, unavailable or error |
| features | Documented numeric vector; null if unavailable |
| prediction | Typed value with target, scale and units; null if unavailable |
| quality | Defined input quality measure, if available; not clinical confidence |
| uncertainty | Calibrated uncertainty, if validated; otherwise null |
| signal_metadata | For signals: sample rate, channels, units and region labels |
| error | Non-sensitive failure information, if applicable |

Virtual hardware supplies timestamped signal windows through software interfaces. Synthetic inputs must carry simulated provenance; replay inputs must be authorized and labeled recorded. Derived inputs are not independent measurements. Never fabricate measured patient physiology, map EMG frequencies directly to pain locations, or count correlated source data twice. Missing data is not a negative finding. Real-patient assessment excludes simulated signals. If evidence is insufficient, abstain. Use no identifiable patient data in examples.

Fusion must align timestamps, preserve target semantics and respect availability. A trained fusion model requires synchronized multimodal training data and compatible labels. The digital twin is an anatomical visualization of supported observations, not a clinically validated patient-specific physiological model.

# SilentVoice — dataset manifest (local inventory + access blockers)

Honest inventory of what is **locally available** versus what must be
**authorized/downloaded**, so training claims stay grounded. No dataset is bundled
in this repository; raw data, extracted features, trained weights and `.env` stay
local (`.gitignore`). Inspected read-only on 2026-12-15. Free disk at inspection:
**~81.6 GB** on C:.

> Rule held throughout: posture/loudness/stimulation are **not** pain. Electrical or
> laser stimulation events are never relabelled as pain; a pre-stimulus window is a
> temporal control, not a pain-free label. Posture labels never train a pain target.

## 1. Locally available (reuse before any download)

### Body / posture (separate local project `SilentVoice_ML`, not this repo)
| Item | Size | Notes |
| --- | --- | --- |
| `POLAR.zip` | 3.0 GB | POLAR posture archive (raw). |
| `nturgbd_skeletons.zip` | 5.9 GB | NTU RGB+D skeletons (action, representation only). |
| `SLP_MICCAI19.zip` | 12.3 GB | SLP in-bed pressure/posture (posture, not pain). |
| `polar_features.csv` | 7.3 MB | Extracted POLAR features. |
| `polar_coverage.json` | — | **Corrected** splits: lying/sitting/standing, participant-disjoint, balanced (train 1500/class, val+test 375/class). |
| `polar_metrics.json` | — | Corrected posture model: balanced accuracy **0.935**; per-class P/R/F1 (lying 0.939, sitting 0.947, standing 0.921 F1). |
| `posture_*.joblib` | 8–25 MB | Trained posture classifiers (historical artifacts; preserved). |

**POLAR label-mapping defect — status: already corrected locally.** The audited
defect (archive ids 2/4/6 → sit/walk/bendover) is **not** present in the current
local extraction: `polar_coverage.json` carries correct `lying/sitting/standing`
labels with participant-disjoint balanced splits, and the model reports 0.935
balanced accuracy. This repo now encodes the verified contract (archive id
**8→lying, 2→sitting, 7→standing**) and a guard against the corrupted mapping in
[`body/preprocessing/polar_labels.py`](../body/preprocessing/polar_labels.py)
(tested). Posture labels remain unusable for pain/abdominal-distress training, so
HARM-Net's abdominal-motion target stays `unavailable` here.

### Face
| Item | Size | Notes |
| --- | --- | --- |
| `checkpoints/resnet18.pth` | 44.7 MB | Frozen encoder (hash-checked at load). |
| `checkpoints/yunet.onnx` | 0.2 MB | Face detector. |
| `checkpoints/face_landmarker.task` | 3.6 MB | MediaPipe landmarker/blendshapes. |
| `cache/{syn,dpd,mesh,temporal}` | ~0.7 GB | Synthetic/temporal face frames (400 jpg + 400 npz, 37 mp4). |

Face observer-rating models train/evaluate in the private face runtime; the live
`FacePipeline` here consumes the same encoder when `checkpoints/` is present (else
gated `unavailable`). UNBC-McMaster / Delaware / SynPAIN are **not present locally**
and are access-restricted (see blockers).

### Pose model asset
`pose_landmarker_full.task` (9 MB) present in `SilentVoice_ML/models` and
`silentvoice_motion/models`; used by the body pipeline.

## 2. Blocked — authorized download required (NOT fetched)

| Dataset | Purpose | Status / blocker |
| --- | --- | --- |
| **ds005307** (OpenNeuro, 7 subj, laser-evoked) | Spinal evoked-response vs control | Not local. Large ESG (10 kHz). **Needs your go-ahead + disk/bandwidth check.** Verify ESG channels, event semantics, participant overlap before use. |
| **ds004388** (40), **ds004389** (26) | Sensory/mixed-nerve representation learning | Not local. Large. Stimulation ≠ pain; representation/auxiliary only. Participant-overlap and license verification required first. |
| **UNBC-McMaster Shoulder Pain** | Face observer-rated pain | Access-restricted (data-use agreement). Not local. |
| **Delaware Pain Database** | Face pain expression | Access-restricted. Not local. |
| **AudioSet / FSD50K** | Non-verbal vocalization / event audio | Not local; large; license/access review required. Events ≠ pain. |

The 73 participant entries across the three spinal datasets are **not** 73 unique
pain patients and must not be pooled as such. No restricted data was downloaded and
**no access controls were bypassed**.

## 3. Current training status (honest)

| Modality | Trained on | Result | Clinical? |
| --- | --- | --- | --- |
| Face | Private runtime (observer-rating task) | existing metrics in face runtime | No |
| Body (posture) | Local POLAR (corrected) | balanced acc 0.935 (posture, **not pain**) | No |
| Body (HARM-Net abdominal) | — | `unavailable` (no abdominal-motion labels) | No |
| Sound (RAST-Net) | Labelled synthetic | top-1 0.94 / macro-F1 ~0.34 (synthetic) | No |
| Spinal (NSTF-Net) | Labelled synthetic | held-out AUROC 1.0 vs baseline ~0.48 (synthetic) | No |
| Fusion | — | learned fusion `unavailable` (no shared labels) | No |

To establish **real** spinal response detection, authorize acquisition of the
OpenNeuro ESG subsets above; training then follows participant-disjoint evaluation
(outer leave-one-subject-out where feasible), train-only normalization, classical
baselines, and calibration/abstention reporting. Until then, learned spinal
inference stays gated and synthetic results are clearly labelled.

## 4. Per-dataset record requirements (to complete on authorized use)

For each dataset before training: official source · license/access terms ·
participants & examples · annotation definitions · class distribution · missing/
invalid records · preprocessing methodology · train/val/test partitions · file
hashes. Record these in this manifest as datasets are authorized and ingested.

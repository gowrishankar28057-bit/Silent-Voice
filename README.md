<div align="center">

# SilentVoice

### Where Silence Meets Science

*“Pain exists even when words don’t.”*

![HealthTech](https://img.shields.io/badge/Domain-HealthTech-FF4B23?style=flat-square)
![Multimodal AI](https://img.shields.io/badge/Technology-Multimodal%20AI-151515?style=flat-square)
[![MIT License](https://img.shields.io/badge/License-MIT-FF4B23?style=flat-square)](LICENSE)

**Team Mute Code** · Track 03 — Health for Those Who Can't Speak Up

[About](#about-silentvoice) · [Facial Intelligence](#facial-intelligence--deep-learning--face-mesh) · [Neuroscience](#neuroscience-foundation--spinal-cord--distress-prediction) · [Solution](#our-solution) · [Architecture](#system-architecture) · [Impact](#intended-impact)

</div>

---


> **Development status — Local research prototype.** The four observation pipelines (Face, Body, Sound, Spinal/NSTF-Net), reliability-aware fusion and a loopback test application now run locally on this branch. Learned clinical outputs are gated `unavailable` unless a reviewed checkpoint is present; any trained demonstration uses clearly-labelled **synthetic** data only. No trained clinical models, weights, datasets or credentials are published (they stay local per `.gitignore`). This is **not** a validated medical device. See the [four-modality build handoff](docs/four-modality-handoff.md) for verified status, tests and launch commands.

## About SilentVoice

SilentVoice is a research-driven healthcare project designed to support patients who cannot reliably communicate pain and discomfort.

Combining multimodal intelligence, biomedical engineering and human-centred design, SilentVoice aims to translate observable signs of distress into meaningful, explainable information for caregivers. Its objective is to bridge the communication gap between patients and healthcare professionals through continuous, non-invasive assistive monitoring.

## The Problem

Patients with communication limitations may depend on caregivers to recognise pain through facial expressions, vocalisations, body movements and other behavioural changes. These indicators can be subtle, inconsistent or difficult to interpret.

Conventional bedside assessments remain essential, but intermittent observation may leave episodes of distress unnoticed between assessments. SilentVoice aims to complement existing clinical practices by supporting earlier recognition and timely caregiver attention.

## Facial Intelligence — Deep Learning & Face Mesh

SilentVoice proposes a computer-vision pathway that studies changes in facial expression over time. A facial landmark model identifies the geometry of the face, while a separately trained deep-learning model investigates patterns associated with possible discomfort.

<p align="center">
  <img src="https://developers.google.com/static/mediapipe/images/solutions/examples/face_landmark.png" alt="Photograph of a person alongside the same face with a triangular facial landmark mesh overlaid on the eyes, eyebrows, nose, mouth and facial outline." width="820">
</p>
<p align="center"><em>Figure 1. Real facial photograph and landmark-mesh overlay. Reference demonstration from <a href="https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker">Google AI Edge — MediaPipe Face Landmarker</a> (documentation: <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, except where otherwise noted). This is an external demonstration of landmark tracking, not a SilentVoice prediction or a pain-labelled patient image.</em></p>

### How facial features become distress indicators

MediaPipe Face Landmarker can estimate 478 three-dimensional facial landmarks and optionally return 52 facial-expression blendshape coefficients. These are geometric and expression descriptors, not pain scores. SilentVoice proposes to use such observations with a trained classifier and temporal analysis to investigate possible pain-related facial behaviour.

| Facial observation | Research relevance |
| :--- | :--- |
| Brow lowering (AU4) | Changes in brow position and tension. |
| Orbital tightening (AU6/AU7) | Cheek raising and eyelid tightening. |
| Nose wrinkling or upper-lip raising (AU9/AU10) | Changes around the nose and upper lip. |
| Eye closure (AU43) | Eye closure assessed in temporal context. |

AU refers to a Facial Action Coding System (FACS) action unit. The above are examples from published pain-expression research, not a rule that any particular expression establishes pain. Blendshape coefficients are not interchangeable with validated FACS labels.

### Proposed facial deep-learning workflow

```mermaid
flowchart LR
    A["Camera frames"] --> B["Face detection and landmark tracking"]
    B --> C{"Usable face observations?"}
    C -->|Yes| D["Facial feature representation"]
    D --> E["Trained deep-learning model"]
    E --> F["Temporal distress indicators and uncertainty"]
    F --> G["Multimodal assessment"]
    C -->|No| H["Mark facial input unavailable"]
    H --> G
    G --> I["Caregiver review when warranted"]

    classDef neutral fill:#ffffff,stroke:#151515,color:#151515
    classDef accent fill:#fff0e9,stroke:#FF4B23,color:#151515
    classDef dark fill:#151515,stroke:#151515,color:#ffffff
    class A,B,D,H neutral
    class C,E,F,G accent
    class I dark
```

The proposed facial model would learn from appropriately authorised, labelled expression data, with independent subject-wise evaluation before deployment. Other observations and patient context would inform the final caregiver-facing assessment. Missing facial evidence must not be interpreted as absence of pain.

**Scientific references:** [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) · [Prkachin & Solomon (2008), pain expression research](https://pubmed.ncbi.nlm.nih.gov/18502049/) · [UNBC-McMaster pain expression archive study](https://experts.mcmaster.ca/scholarly-works/1725573).

Facial expressions alone cannot establish the presence, intensity or anatomical origin of pain. This workflow describes the proposed approach; clinical performance remains unvalidated.

## Neuroscience Foundation — Spinal Cord & Distress Prediction

The spinal cord is a major relay and processing structure between the peripheral nervous system and the brain. Nociceptive signals from the body enter through sensory roots, undergo processing in the dorsal horn and can travel through ascending pathways to higher brain centres. These pathways are also influenced by descending modulation.

### Human spinal anatomy

<p align="center">
  <img src="docs/vertebral-column.jpg" alt="Anatomical illustration of the human vertebral column in lateral view, labelled cervical, thoracic, lumbar, sacral and coccygeal regions." width="720">
</p>
<p align="center"><em>Figure 2. Human vertebral column — 3D-style anatomical illustration supplied for project documentation.</em></p>

The illustration depicts the **vertebral column (bony spine)**, which protects the spinal cord within the vertebral canal. The neural spinal cord is distinct from the surrounding bones. In particular, there are seven cervical vertebrae (C1–C7) but eight cervical spinal cord segments and pairs of cervical spinal nerves (C1–C8). Vertebral levels and spinal cord segment levels do not correspond exactly.

The following table describes neural segments, rather than the numbered vertebrae in Figure 2. The illustration is for anatomical orientation only; it is not a validated clinical model or an electrode placement guide.

| Anatomical region | Relevance |
| :--- | :--- |
| Cervical segments (C1–C8) | Sensory pathways associated with the neck and upper limbs. |
| Thoracic segments (T1–T12) | Sensory pathways associated primarily with the trunk. |
| Lumbar, sacral and coccygeal segments | Additional spinal regions; outside the initial upper-body research scope. |
| Dorsal horn and ascending pathways | Processing and transmission of nociceptive information. |

### Scientific principle

Electrospinography (ESG) is a non-invasive electrophysiological research technique for studying spinal cord responses. Published studies have demonstrated surface recordings of evoked sensory and nociceptive responses under controlled experimental conditions.

SilentVoice investigates whether spinal biosignal observations could complement facial, vocal and movement indicators when assessing possible distress. The initial research focus is upper-body sensory pathways.

Spinal activity does not directly reveal a person's subjective pain intensity, and overlapping neural pathways and physiological artefacts limit anatomical interpretation. Exact pain localisation from spontaneous surface recordings is an open research question, not an established capability of SilentVoice.

### Proposed spinal prediction workflow

```mermaid
flowchart TD
    A["Experimental spinal biosignal observations"] --> B["Signal quality assessment"]
    B --> C{"Usable evidence?"}
    C -->|Yes| D["Research-stage signal interpretation"]
    C -->|No| E["Mark spinal input unavailable"]
    F["Facial, vocal and movement observations"] --> G["Multimodal distress assessment"]
    D --> G
    E --> G
    H["Relevant patient context"] --> G
    G --> I{"Potential distress warrants review?"}
    I -->|Yes| J["Explainable caregiver alert"]
    I -->|No| K["Continue observation"]
    J --> L["Human assessment"]

    classDef neutral fill:#ffffff,stroke:#151515,color:#151515
    classDef accent fill:#fff0e9,stroke:#FF4B23,color:#151515
    classDef dark fill:#151515,stroke:#151515,color:#ffffff
    class A,B,D,E,F,H,K neutral
    class C,G,I accent
    class J,L dark
```

The intended outcome is a caregiver-facing indication of possible distress, supported by available observations and accompanied by uncertainty. Anatomical inference remains experimental. An unavailable or inconclusive signal must never be treated as evidence that a patient is pain-free.

### Selected scientific references

- Nierula et al. (2024). [A multichannel electrophysiological approach to noninvasively and precisely record human spinal cord activity](https://doi.org/10.1371/journal.pbio.3002828). *PLOS Biology.* Demonstrates non-invasive spinal recordings, including controlled nociceptive responses.
- Gabrieli et al. (2025). [Electrical Spinal Imaging: A noninvasive, high-resolution approach that enables electrophysiological mapping of the human spinal cord](https://doi.org/10.1371/journal.pbio.3003116). *PLOS Biology.* Investigates spatial mapping of evoked spinal electrical activity.
- [Central Pain Pathways: The Spinothalamic Tract](https://www.ncbi.nlm.nih.gov/books/NBK10967/). *Neuroscience, NCBI Bookshelf.* Background on ascending nociceptive pathways.

These sources support the neuroscience rationale, not clinical validation of the proposed system.

## Motion Intelligence — Body Movement Analysis

SilentVoice proposes a camera-based motion analysis pathway to investigate changes in posture, guarding, restlessness and movement patterns associated with possible discomfort.

<p align="center">
  <img src="https://mdpi-res.com/applsci/applsci-12-03087/article_deploy/html/images/applsci-12-03087-g006-550.jpg" alt="Four clinical photographs of bedridden hospital patients with estimated upper-body skeletal landmarks overlaid, illustrating posture recognition while covered by blankets." width="820">
</p>
<p align="center"><em>Figure 3. Hospital-bed posture monitoring with skeletal landmark tracking. Reproduced unchanged from Chiang et al. (2022), <a href="https://doi.org/10.3390/app12063087">Applied Sciences 12(6), 3087, Figure 6</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. External clinical posture-recognition examples, not SilentVoice model outputs or pain-detection validation.</em></p>

**Proposed workflow:** Camera frames → body landmark and pose tracking → temporal movement features → research-stage motion model → multimodal distress assessment.

Movement patterns can also reflect routine activity, neurological conditions or environmental factors. The proposed model will report uncertainty and will require independent evaluation.

## Sound Intelligence — Acoustic Distress Analysis

SilentVoice proposes a microphone-based acoustic analysis pathway to investigate non-verbal vocalisations such as groaning, moaning or crying that may accompany discomfort.

<p align="center">
  <img src="https://upload.wikimedia.org/wikipedia/commons/1/1e/Human_voice_spectrogram.jpg" alt="Frequency spectrogram of a recorded female speaking voice, showing time-varying harmonic patterns over a frequency range of zero to five thousand hertz." width="720">
</p>
<p align="center"><em>Figure 4. Human voice spectrogram (0–5,000 Hz) — Mysid and Dvortygirl, <a href="https://commons.wikimedia.org/wiki/File:Human_voice_spectrogram.jpg">reference image</a>, <a href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA 3.0</a>, unchanged. An ordinary speech recording, not a pain-labelled sound or a SilentVoice model output.</em></p>

**Proposed workflow:** Audio observations → signal quality and noise assessment → acoustic features (such as log-mel spectrograms) → research-stage audio model → multimodal distress assessment.

Background sounds, speech and other sources of noise must be distinguished from patient vocalisations. Audio observations alone do not establish pain, and unavailable input must not be interpreted as absence of distress.

## Our Solution

SilentVoice proposes an intelligent bedside monitoring system that combines complementary patient observations with contextual information to identify possible distress.

When potential distress is detected, the system is designed to notify caregivers with an explanation of the observed indicators, rather than presenting an unexplained prediction.

### How It Works

```mermaid
flowchart LR
    A["Patient observations"] --> B["Multimodal analysis"]
    B --> C["Possible distress detected"]
    C --> D["Explainable alert"]
    D --> E["Caregiver assessment"]

    classDef neutral fill:#ffffff,stroke:#151515,color:#151515
    classDef accent fill:#fff0e9,stroke:#FF4B23,color:#151515
    class A,B,E neutral
    class C,D accent
```

## System Architecture

The proposed system is organised into modular layers for observation, processing, intelligence and caregiver communication.

```mermaid
flowchart TB
    subgraph INPUT["01 · Observation Layer"]
        direction LR
        A["Facial cues"]
        B["Vocal cues"]
        C["Movement patterns"]
        D["Experimental spinal biosignals"]
    end

    subgraph PROCESS["02 · Processing Layer"]
        P["Data preparation and signal quality assessment"]
    end

    subgraph INTEL["03 · Intelligence Layer"]
        direction LR
        F["Feature analysis and fusion"]
        G["Distress assessment and uncertainty"]
        F --> G
    end

    subgraph DECISION["04 · Decision Layer"]
        direction LR
        H["Context-aware alert logic"]
        I["Explanation generation"]
        H --> I
    end

    subgraph OUTPUT["05 · Caregiver Interface"]
        direction LR
        J["Bedside dashboard"]
        K["Visual and voice notifications"]
    end

    A --> P
    B --> P
    C --> P
    D --> P
    P --> F
    G --> H
    X["Relevant patient context"] --> H
    I --> J
    I --> K
    J --> L["Caregiver review"]
    K --> L
    H --> M["Local event records"]

    classDef neutral fill:#ffffff,stroke:#151515,color:#151515
    classDef accent fill:#fff0e9,stroke:#FF4B23,color:#151515
    classDef dark fill:#151515,stroke:#151515,color:#ffffff
    class A,B,C,D,P,X,M neutral
    class F,G,H,I accent
    class J,K,L dark
```

| Layer | Function |
| :--- | :--- |
| Observation | Captures complementary indicators of possible discomfort. |
| Processing | Prepares observations for analysis and assesses input quality. |
| Intelligence | Combines available evidence to identify potential distress and communicate uncertainty. |
| Decision | Considers relevant patient context, uncertainty and alert explanations. |
| Interface | Presents accessible information and notifications for caregiver review. |

*Conceptual public architecture. Detailed implementation and experimental sensing methods are outside the scope of this diagram.*

## Key Capabilities

- **Multimodal intelligence** — Combines complementary patient observations rather than relying on a single indicator.
- **Continuous monitoring** — Aims to identify signs of distress between routine clinical assessments.
- **Context-aware assessment** — Considers individual behavioural differences and relevant care context.
- **Explainable alerts** — Communicates the observed reasons behind a distress notification.
- **Non-invasive approach** — Prioritises patient comfort and compatibility with bedside care.
- **Privacy-conscious design** — Prioritises local processing and minimises unnecessary exposure of patient information.

## Intended Applications

| Care setting | Intended purpose |
| :--- | :--- |
| Intensive and postoperative care | Support observation when patients cannot reliably self-report discomfort. |
| Neurological rehabilitation | Assist caregivers supporting patients with communication impairments. |
| Dementia and elderly care | Help recognise changes in non-verbal pain-related behaviour. |
| Supported care environments | Assist individuals with limited verbal communication. |

## Research Foundation

SilentVoice draws on established work in non-verbal pain assessment, biomedical signal analysis, multimodal machine learning and human-centred healthcare interfaces.

The engineering approach prioritises interpretable results, reliable observations, appropriate uncertainty reporting and human oversight.

## Intended Impact

SilentVoice aims to support earlier recognition of distress, more informed caregiver assessments and improved accessibility of patient monitoring. It seeks to reduce avoidable delays in care while preserving clinical judgement and patient dignity.

> **Project status:** Research and prototype development. The architecture and capabilities above describe the proposed system, not validated clinical performance. SilentVoice is not a clinically validated medical device and does not replace professional assessment.

## Engineering Documentation

[Final implementation](docs/FINAL_IMPLEMENTATION.md) · [NeuroTwin integration](docs/NEUROTWIN_INTEGRATION.md) · [ElevenLabs setup](docs/ELEVENLABS_SETUP.md) · [Validation summary](docs/VALIDATION_SUMMARY.md) · [Dataset manifest](docs/DATASET_MANIFEST.md) · [Four-modality handoff](docs/four-modality-handoff.md) · [Data contracts](docs/data-contract.md)

### Running the local research prototype

The source is organised into flat modality packages (`face/`, `body/`, `sound/`, `spinal/`, `multimodal/`) and a loopback `application/`. Python needs `numpy` + `torch`; set `PYTHONPATH` to the repo root.

```powershell
# Backend app launcher: preflight checks + start on 127.0.0.1
python -P -B -m application.backend.launch --port 8000
#   /live    A. live camera + microphone check (face · body · sound)
#   /replay  B. NeuroTwin spinal replay (virtual hammer → amplifier/ADC → NSTF-Net → demo monitor)

python -P -B -m application.backend.run --self-test    # headless end-to-end check
./application/backend/run.ps1                           # PowerShell launcher

# The frontend has its own single-command launcher (by Sarvesh):
python -P -B -m application.frontend.run_neurotwin
```

Optional voice (off by default): copy `.env.example` to `.env` and set `ELEVENLABS_*` to enable ElevenLabs caregiver audio; without a key the app uses a local speech/text fallback. See [ElevenLabs setup](docs/ELEVENLABS_SETUP.md).

**Normal = no active alert, not pain-free.** Missing evidence is reported as `unavailable`, never as a negative finding. The camera/microphone are never exposed to the network; optional voice notification is off by default with a local fallback. Weights, datasets, recordings and credentials remain local and are never pushed.

## Team

**Mute Code** — SilentVoice  
Unscripted HealthTech Buildathon · Track 03

Public repository materials are available under the existing [MIT License](LICENSE).

---

<div align="center">

**Because silence should never delay care.**

</div>

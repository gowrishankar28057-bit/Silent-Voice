<div align="center">

# SilentVoice

### Where Silence Meets Science

*“Pain exists even when words don’t.”*

![HealthTech](https://img.shields.io/badge/Domain-HealthTech-FF4B23?style=flat-square)
![Multimodal AI](https://img.shields.io/badge/Technology-Multimodal%20AI-151515?style=flat-square)
[![MIT License](https://img.shields.io/badge/License-MIT-FF4B23?style=flat-square)](LICENSE)

**Team Mute Code** · Track 03 — Health for Those Who Can't Speak Up

[About](#about-silentvoice) · [Neuroscience](#neuroscience-foundation--spinal-cord--distress-prediction) · [Solution](#our-solution) · [Architecture](#system-architecture) · [Impact](#intended-impact)

</div>

---

## About SilentVoice

SilentVoice is a research-driven healthcare project designed to support patients who cannot reliably communicate pain and discomfort.

Combining multimodal intelligence, biomedical engineering and human-centred design, SilentVoice aims to translate observable signs of distress into meaningful, explainable information for caregivers. Its objective is to bridge the communication gap between patients and healthcare professionals through continuous, non-invasive assistive monitoring.

## The Problem

Patients with communication limitations may depend on caregivers to recognise pain through facial expressions, vocalisations, body movements and other behavioural changes. These indicators can be subtle, inconsistent or difficult to interpret.

Conventional bedside assessments remain essential, but intermittent observation may leave episodes of distress unnoticed between assessments. SilentVoice aims to complement existing clinical practices by supporting earlier recognition and timely caregiver attention.

## Neuroscience Foundation — Spinal Cord & Distress Prediction

The spinal cord is a major relay and processing structure between the peripheral nervous system and the brain. Nociceptive signals from the body enter through sensory roots, undergo processing in the dorsal horn and can travel through ascending pathways to higher brain centres. These pathways are also influenced by descending modulation.

### Human spinal anatomy

<p align="center">
  <img src="docs/vertebral-column.jpg" alt="Anatomical illustration of the human vertebral column in lateral view, labelled cervical, thoracic, lumbar, sacral and coccygeal regions." width="720">
</p>
<p align="center"><em>Figure 1. Human vertebral column — 3D-style anatomical illustration supplied for project documentation.</em></p>

The illustration depicts the **vertebral column (bony spine)**, which protects the spinal cord within the vertebral canal. The neural spinal cord is distinct from the surrounding bones. In particular, there are seven cervical vertebrae (C1–C7) but eight cervical spinal cord segments and pairs of cervical spinal nerves (C1–C8). Vertebral levels and spinal cord segment levels do not correspond exactly.

The following table describes neural segments, rather than the numbered vertebrae in Figure 1. The illustration is for anatomical orientation only; it is not a validated clinical model or an electrode placement guide.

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

## Team

**Mute Code** — SilentVoice  
Unscripted HealthTech Buildathon · Track 03

Public repository materials are available under the existing [MIT License](LICENSE).

---

<div align="center">

**Because silence should never delay care.**

</div>

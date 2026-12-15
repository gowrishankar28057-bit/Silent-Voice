"""Spinal module: NSTF-Net candidate for evoked spinal-region electrophysiology.

Fourth modality (dev/spinal-nstf). This is a SIMULATION-and-replay pipeline for
recorded or synthetic spinal-region signals (ESG-style channels), never a
patient-connected medical device. The virtual NeuroTwin hardware supplies
timestamped signal windows through software only; no circuit touches a person.

Honesty gates mirror face/body/sound:
  * Measured/engineering stages (ADC reconstruction, SSP, PSD) are deterministic
    and testable.
  * A LEARNED response-class score requires a reviewed checkpoint trained on
    genuine evoked-response/control labels with participant-disjoint evaluation.
    Without it, NSTFNetInference returns 'unavailable' -- never a fabricated or
    random score.
  * Electrical-stimulation / laser-evoked response is NOT pain and is never
    relabelled as pain. A pre-stimulus window is a temporal control, not a
    pain-free ground truth. The simulated stimulus region is not model-localized
    anatomy.

Flat package path mirrors face/, body/, sound/ and multimodal/.
"""
from pathlib import Path
__path__.extend(str(Path(__file__).parent / p)
                for p in ("signal_processing", "mathematics", "models",
                          "inference", "training", "validation"))

"""Multimodal integration: one camera (face + abdomen), one microphone.

Aligns per-modality observation records on a common monotonic clock and applies a
reliability-aware fusion equation. No synchronized, shared-label multimodal
dataset exists, so a TRAINED fusion score is 'unavailable': the integration
delivers synchronized independent evidence streams and a live combined preview,
which is a valid engineering deliverable, not trained clinical fusion. Flat
package path mirrors face/, body/ and sound/.
"""
from pathlib import Path
__path__.extend(str(Path(__file__).parent / p)
                for p in ("fusion", "synchronization", "inference", "training", "validation"))

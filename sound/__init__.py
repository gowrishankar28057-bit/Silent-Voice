"""Sound module: acoustic-event signal processing (RAST-Net candidate).

Observed acoustic events (groan, cry, whimper, grunt, speech, laughter, cough,
scream) from one microphone -- never pain inferred from loudness or silence, and
source attribution defaults to unknown. No validated vocal-pain labels and no
licensed pretrained encoder are bundled here, so learned RAST-Net outputs stay
'unavailable'; only measured acoustic features are reported. Flat package path
mirrors face/ and body/.
"""
from pathlib import Path
__path__.extend(str(Path(__file__).parent / p)
                for p in ("models", "training", "preprocessing", "inference", "validation", "mathematics"))

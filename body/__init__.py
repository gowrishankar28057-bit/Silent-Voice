"""Body module: abdominal-motion signal processing with a stable flat CLI.

HARM-Net v2.0 candidate (dev/three-modality). Target is VISIBLE abdominal
expansion/contraction, respiratory-like motion, residual movement and hand
proximity from one RGB camera -- not whole-body activity, internal organ
function, muscle tension or pain. No validated abdominal-motion or pain labels
exist, so learned HARM-Net outputs stay 'unavailable'; only measured signal
features are reported. Flat package path mirrors face/.
"""
from pathlib import Path
__path__.extend(str(Path(__file__).parent / p)
                for p in ("models", "training", "preprocessing", "inference", "validation", "mathematics"))

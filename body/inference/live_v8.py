"""Reuse V7 UI and trained weights; remove unvalidated geometry overrides."""
import os
import sys
from posture_v7 import LABELS


def decide(f, raw, score, margin):
    if f is None:
        return 'unknown', None, 'tracking unavailable', None
    # Do not overwrite the trained classification with screen-angle rules.
    # Default 0.0 reproduces the raw classification stage for diagnosis.
    threshold = float(os.environ.get('SV_POSTURE_MIN_SCORE', '0.0'))
    if not 0 <= threshold <= 1:
        raise ValueError('SV_POSTURE_MIN_SCORE must be in [0,1]')
    if raw not in LABELS or score < threshold:
        return 'unknown', None, 'low model score', None
    return raw, score, 'ML only (no geometry override)', None


def main():
    import live_v7
    live_v7.decide = decide
    # Preserve the existing model by default; accepts --posture-model and all V7 flags.
    live_v7.main()


if __name__ == '__main__':
    main()

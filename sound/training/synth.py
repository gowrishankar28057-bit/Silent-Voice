"""SYNTHETIC acoustic-event dataset generator (NOT clinical).

Synthesises short audio with a distinct spectral signature per event, runs it
through the real Log-Mel front end, and labels each window with one active event.
Per-speaker pitch bias allows participant-disjoint splits. This exercises the
RAST-Net training/inference path end-to-end; it is simulated audio and must never
be treated as validated vocal-pain evidence or mixed with human ratings.
"""
import numpy as np
from sound.features import FS, WIN_S, log_mel, frame_quality
from sound.rastnet import EVENTS

T_FRAMES = 32
# event -> (center_hz, amplitude, vibrato_hz); center 0 => broadband bursts (cough)
PROTO = {"groan": (150, 0.35, 0), "cry": (400, 0.5, 6), "whimper": (300, 0.22, 3),
         "grunt": (120, 0.4, 0), "speech": (220, 0.4, 2), "laughter": (260, 0.5, 11),
         "cough": (0, 0.6, 0), "scream": (820, 0.8, 0)}


def _resample(a, T=T_FRAMES):
    return a[np.linspace(0, len(a) - 1, T).round().astype(int)]


def _audio(rng, event, spk_bias):
    t = np.arange(0, WIN_S, 1.0 / FS)
    c, amp, vib = PROTO[event]
    if c <= 0:
        x = np.zeros(t.size, np.float32)
        for onset in rng.uniform(0, WIN_S - 0.2, size=2):
            i = int(onset * FS)
            x[i:i + int(0.15 * FS)] += rng.standard_normal(int(0.15 * FS)).astype(np.float32)
        x *= amp
    else:
        c = c * (1 + spk_bias * 0.05)
        f = c * (1 + (0.02 * np.sin(2 * np.pi * vib * t) if vib else 0.0))
        x = amp * np.sin(2 * np.pi * f * t) + 0.3 * amp * np.sin(2 * np.pi * 2 * f * t)
    x = x + 0.02 * rng.standard_normal(t.size)
    return np.clip(x, -1, 1).astype(np.float32)


def make_dataset(n_speakers=24, per_event=4, seed=0):
    rng = np.random.default_rng(seed)
    X, Y, Q, S = [], [], [], []
    for spk in range(n_speakers):
        sb = rng.normal(0, 1)
        for ei, e in enumerate(EVENTS):
            for _ in range(per_event):
                a = _audio(rng, e, sb)
                X.append(_resample(log_mel(a)))
                y = np.zeros(len(EVENTS), np.float32)
                y[ei] = 1.0
                Y.append(y)
                Q.append(_resample(frame_quality(a)))
                S.append(spk)
    return (np.asarray(X, np.float32), np.asarray(Y, np.float32),
            np.asarray(Q, np.float32), np.asarray(S))


if __name__ == "__main__":
    X, Y, Q, S = make_dataset(n_speakers=6, per_event=2, seed=1)
    assert X.shape[1:] == (T_FRAMES, 64) and Y.shape[1] == len(EVENTS)
    assert np.allclose(Y.sum(1), 1.0)
    print("PASS sound.synth  X=%s events=%d speakers=%d" % (X.shape, len(EVENTS), len(np.unique(S))))

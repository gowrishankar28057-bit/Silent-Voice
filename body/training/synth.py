"""SYNTHETIC abdominal-motion dataset generator (NOT clinical).

Builds labelled x_B(t) windows for a binary 'motion event vs still' task from a
constructed generative model, with per-subject bias so splits can be made
participant-disjoint. This exists to exercise and demonstrate the HARM-Net
training/inference path end-to-end. It is simulated data: never present models
trained on it as clinical validation, and never mix it with human observer
ratings.
"""
import numpy as np
from body.harmnet import INPUT_DIM

CLASS_NAMES = ("still", "motion_event")


def _window(rng, label, T, bias):
    t = np.arange(T)
    row = np.zeros((T, INPUT_DIM), np.float32)
    f = rng.uniform(0.2, 0.4)
    row[:, 0] = 0.3 * np.sin(2 * np.pi * (f * 3) * t / T)   # B_hat breathing band
    row[:, 5] = f                                          # F dominant freq
    row[:, 9] = rng.uniform(0.6, 1.0)                      # Q quality
    row[:, 10] = 1.0                                       # validity
    if label == 1:
        D = np.clip(np.cumsum(rng.normal(0.08, 0.05, T)), -1, 1)
        row[:, 2] = D                                      # displacement
        row[:, 3] = np.gradient(D)                         # velocity
        row[:, 4] = np.gradient(np.gradient(D))            # acceleration
        row[:, 1] = rng.normal(0.0, 0.30, T)               # residual R_hat
        row[:, 6] = rng.normal(0.12, 0.20, T)              # signed expansion E
        row[:, 7] = rng.uniform(0.10, 0.50)                # irregularity
        row[:, 8] = rng.uniform(0.40, 0.90)                # hand proximity G
    else:
        row[:, 1] = rng.normal(0.0, 0.04, T)
        row[:, 6] = rng.normal(0.0, 0.03, T)
        row[:, 7] = rng.uniform(0.0, 0.15)
        row[:, 8] = rng.uniform(0.0, 0.20)
    return (row + bias).astype(np.float32)


def make_dataset(n_subjects=48, windows=16, T=20, seed=0):
    rng = np.random.default_rng(seed)
    X, Y, Q, S = [], [], [], []
    for s in range(n_subjects):
        bias = rng.normal(0, 0.08, INPUT_DIM).astype(np.float32)
        bias[9] = 0.0
        bias[10] = 0.0  # keep quality/validity channels clean
        for _ in range(windows):
            label = int(rng.integers(0, 2))
            w = _window(rng, label, T, bias)
            X.append(w)
            Y.append(label)
            Q.append(w[:, 9].copy())
            S.append(s)
    return (np.asarray(X, np.float32), np.asarray(Y, np.float32),
            np.asarray(Q, np.float32), np.asarray(S))


if __name__ == "__main__":
    X, Y, Q, S = make_dataset(seed=1)
    assert X.shape[1:] == (20, INPUT_DIM) and set(np.unique(Y)) <= {0.0, 1.0}
    assert len(np.unique(S)) == 48
    print("PASS body.synth  X=%s subjects=%d positives=%.2f" % (X.shape, len(np.unique(S)), Y.mean()))

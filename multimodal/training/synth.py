"""SYNTHETIC paired multimodal dataset generator (NOT clinical).

Each window has ONE shared latent state; every modality emits a weak, noisy
feature vector along a class direction, so no single modality separates the
classes well but the three fused do. Subject bias enables participant-disjoint
splits. This demonstrates the reliability-aware fusion training path on
genuinely paired samples; it is simulated data, never real synchronized
observations, and never clinical evidence.
"""
import numpy as np

DIMS = {"face": 8, "body": 11, "sound": 6}
MODALITIES = tuple(sorted(DIMS))


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def make_dataset(n_subjects=40, windows=16, seed=0, sep=0.55, noise=1.0):
    rng = np.random.default_rng(seed)
    dirs = {m: _unit(rng.standard_normal(d)) for m, d in DIMS.items()}
    feats = {m: [] for m in MODALITIES}
    avail = {m: [] for m in MODALITIES}
    qual = {m: [] for m in MODALITIES}
    Y, S = [], []
    for subj in range(n_subjects):
        sbias = {m: rng.normal(0, 0.1, d) for m, d in DIMS.items()}
        for _ in range(windows):
            s = int(rng.integers(0, 2))
            sign = 1.0 if s == 1 else -1.0
            for m, d in DIMS.items():
                z = sign * sep * dirs[m] + noise * rng.standard_normal(d) + sbias[m]
                feats[m].append(z.astype(np.float32))
                avail[m].append(1.0)
                qual[m].append(float(rng.uniform(0.6, 1.0)))
            Y.append(float(s))
            S.append(subj)
    feats = {m: np.asarray(v, np.float32) for m, v in feats.items()}
    avail = {m: np.asarray(v, np.float32) for m, v in avail.items()}
    qual = {m: np.asarray(v, np.float32) for m, v in qual.items()}
    return feats, avail, qual, np.asarray(Y, np.float32), np.asarray(S)


if __name__ == "__main__":
    feats, avail, qual, Y, S = make_dataset(seed=1)
    assert feats["body"].shape[1] == 11 and feats["face"].shape[1] == 8
    assert len(np.unique(S)) == 40 and set(np.unique(Y)) == {0.0, 1.0}
    print("PASS multimodal.synth  bodydim=%d positives=%.2f" % (feats["body"].shape[1], Y.mean()))

"""Labelled SYNTHETIC spinal dataset generator (subject-disjoint).

Builds 'evoked' vs 'control' windows with per-subject variation so that a
participant-disjoint split is meaningful and leakage can be tested. This is a
clearly-labelled demonstration fixture, NOT real electrophysiology and NOT pain:
'control' is a temporal control. Real training requires authorized datasets with
genuine evoked-response/control labels and participant-disjoint evaluation
(ds005307 laser-evoked, etc.) -- see docs; not bundled.
"""
import numpy as np

from spinal.signal_processing.simulate import simulate_window, N_CH


def generate_dataset(n_subjects=12, trials_per_class=8, n_channels=N_CH, seed=0):
    """Return (X [N,C,T], y [N], subjects [N]). Per-subject amplitude/offset
    variation; both conditions present for every subject."""
    rng = np.random.default_rng(seed)
    X, y, subj = [], [], []
    for s in range(n_subjects):
        amp = float(rng.uniform(6.0, 10.0))          # subject-specific evoked amplitude
        base_seed = 1000 + s * 97
        for k in range(trials_per_class):
            ev, _ = simulate_window("evoked", n_channels=n_channels,
                                    seed=base_seed + k, amp_uv=amp)
            ct, _ = simulate_window("control", n_channels=n_channels,
                                    seed=base_seed + 500 + k, amp_uv=amp)
            X.append(ev); y.append(1); subj.append(s)
            X.append(ct); y.append(0); subj.append(s)
    return np.stack(X), np.array(y), np.array(subj)


def subject_split(subjects, seed=0, frac_train=0.6, frac_val=0.2):
    """Participant-disjoint train/val/test index sets (no subject in two splits)."""
    uniq = np.unique(subjects)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_tr = max(1, int(round(frac_train * n)))
    n_va = max(1, int(round(frac_val * n)))
    tr, va, te = uniq[:n_tr], uniq[n_tr:n_tr + n_va], uniq[n_tr + n_va:]
    if len(te) == 0:                                  # guarantee a test subject
        te = va[-1:]; va = va[:-1]
    idx = lambda group: np.where(np.isin(subjects, group))[0]
    return idx(tr), idx(va), idx(te), (tr, va, te)


if __name__ == "__main__":
    X, y, subj = generate_dataset()
    assert X.ndim == 3 and set(np.unique(y)) == {0, 1}
    tr, va, te, groups = subject_split(subj)
    # disjoint subjects across splits
    assert not (set(subj[tr]) & set(subj[te]))
    assert not (set(subj[tr]) & set(subj[va]))
    print("PASS spinal.synth  X=%s subjects train/val/test=%d/%d/%d"
          % (X.shape, len(groups[0]), len(groups[1]), len(groups[2])))

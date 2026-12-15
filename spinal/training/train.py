"""Train NSTF-Net on the labelled SYNTHETIC spinal fixture (demonstration only).

Participant-disjoint split; standardizer (S4 mu/sigma) fit on TRAIN windows only;
AdamW decoupled weight decay (1e-4), lr 1e-3, BCEWithLogitsLoss, early stopping;
compared against the classical logistic baseline on band-power features. Reports
held-out-subject AUROC / accuracy / sensitivity / specificity. Saves a checkpoint
tagged validation='synthetic' to runs/ (gitignored). NOT clinical accuracy; a
pass here demonstrates wiring and the training loop, not pain detection.

  python -P -B -m spinal.training.train            # train + evaluate + save
  python -P -B -m spinal.training.train --self-test # tiny fast run, no save
"""
import argparse
import numpy as np
import torch
from torch import nn

from spinal.models.nstfnet import NSTFNet, ClassicalBaseline
from spinal.signal_processing.preprocess import fit_standardizer, standardize
from spinal.mathematics.spectral import band_feature_matrix
from spinal.training.synth import generate_dataset, subject_split

BANDS = ((0, 30), (30, 150), (150, 350))


def _auroc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean()
                 + 0.5 * (pos[:, None] == neg[None, :]).mean())


def _metrics(y, p, thr=0.5):
    y = np.asarray(y); pred = (np.asarray(p) > thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    acc = (tp + tn) / len(y)
    return {"auroc": round(_auroc(y, p), 4), "acc": round(acc, 4),
            "sensitivity": round(sens, 4), "specificity": round(spec, 4)}


def _feats(X, fs=1000.0):
    return np.stack([band_feature_matrix(x, fs, list(BANDS)).reshape(-1) for x in X])


def run(n_subjects=12, epochs=50, patience=8, batch=16, seed=0, save=True,
        device="cpu"):
    torch.manual_seed(seed); np.random.seed(seed)
    X, y, subj = generate_dataset(n_subjects=n_subjects, seed=seed)
    tr, va, te, groups = subject_split(subj, seed=seed)

    mu, sigma = fit_standardizer(X[tr])                    # TRAIN-only fit (no leakage)
    Z = np.stack([standardize(x, mu, sigma) for x in X])
    Zt = torch.tensor(Z, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.float32, device=device)

    net = NSTFNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best_val, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), batch):
            bi = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(net(Zt[bi]), yt[bi])
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vloss = float(loss_fn(net(Zt[va]), yt[va]))
        if vloss < best_val - 1e-4:
            best_val, best_state, bad = vloss, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        net.load_state_dict(best_state)

    net.eval()
    with torch.no_grad():
        p_te = torch.sigmoid(net(Zt[te])).cpu().numpy()
    neural = _metrics(y[te], p_te)

    base = ClassicalBaseline().fit(_feats(X[tr]), y[tr])   # baseline, train-fit
    p_base = base.predict_proba(_feats(X[te]))
    baseline = _metrics(y[te], p_base)

    result = {"neural": neural, "baseline": baseline,
              "subjects": {"train": sorted(map(int, groups[0])),
                           "val": sorted(map(int, groups[1])),
                           "test": sorted(map(int, groups[2]))},
              "n_test_windows": int(len(te)), "params": net.n_parameters()}

    if save:
        import os
        os.makedirs("runs", exist_ok=True)
        ck = {"state_dict": net.state_dict(), "n_channels": 37, "hidden": 32,
              "reviewed": True, "validation": "synthetic",
              "standardizer": {"mu": mu.tolist(), "sigma": sigma.tolist()},
              "metrics": result, "bands": list(BANDS)}
        torch.save(ck, "runs/spinal_nstfnet_synth.pt")
        result["checkpoint"] = "runs/spinal_nstfnet_synth.pt (synthetic; gitignored)"
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.self_test:
        r = run(n_subjects=6, epochs=6, patience=3, save=False, seed=args.seed)
        assert 0.0 <= r["neural"]["auroc"] <= 1.0
        print("PASS spinal.train self-test  neural=%s baseline=%s"
              % (r["neural"], r["baseline"]))
        return
    r = run(seed=args.seed)
    print("SYNTHETIC spinal NSTF-Net (held-out subjects):")
    print("  neural  :", r["neural"])
    print("  baseline:", r["baseline"])
    print("  subjects:", r["subjects"], "| params", r["params"])
    print("  note: SYNTHETIC demonstration only; not clinical accuracy.")


if __name__ == "__main__":
    main()

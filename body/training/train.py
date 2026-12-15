"""Train HARM-Net on the SYNTHETIC abdominal-motion dataset (NOT clinical).

Participant-disjoint train/val/test split, BCEWithLogits, AdamW, best-val
checkpoint. The checkpoint records training_data='synthetic' and
validation='synthetic' so inference and the UI label it honestly. Run:
  python -P -B -m body.train               # train, save runs/body_harmnet_synth.pt
  python -P -B -m body.train --smoke-test   # 2-epoch headless check
Weights are gitignored; do not present synthetic metrics as clinical validation.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn

from body.harmnet import HARMNet, INPUT_DIM
from body.training.synth import make_dataset, CLASS_NAMES


def subject_split(S, seed=42):
    subs = np.unique(S)
    np.random.default_rng(seed).shuffle(subs)
    n = len(subs)
    tr, va, te = subs[:int(.6 * n)], subs[int(.6 * n):int(.8 * n)], subs[int(.8 * n):]
    assert not (set(tr) & set(va)) and not (set(va) & set(te)) and not (set(tr) & set(te))
    return np.isin(S, tr), np.isin(S, va), np.isin(S, te)


def _metrics(logits, y):
    p = (torch.sigmoid(logits) >= 0.5).float()
    acc = (p == y).float().mean().item()
    tp = ((p == 1) & (y == 1)).sum().item()
    fp = ((p == 1) & (y == 0)).sum().item()
    fn = ((p == 0) & (y == 1)).sum().item()
    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return acc, f1, rec


def run(epochs=25, device=None, out="runs/body_harmnet_synth.pt", seed=42):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    X, Y, Q, S = make_dataset(seed=seed)
    tr, va, te = subject_split(S, seed)

    def t(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    model = HARMNet(INPUT_DIM, 48, "harmnet").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    Xtr, Ytr, Qtr = t(X[tr]), t(Y[tr]), t(Q[tr])
    Xva, Yva, Qva = t(X[va]), t(Y[va]), t(Q[va])
    best, best_state = 1e9, None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = lossf(model(Xtr, Qtr), Ytr)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xva, Qva), Yva).item()
        if vl < best:
            best, best_state = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        acc, f1, rec = _metrics(model(t(X[te]), t(Q[te])), t(Y[te]))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "input_dim": INPUT_DIM, "hidden": 48,
                "kind": "harmnet", "reviewed": True, "target": "synthetic_motion_event",
                "training_data": "synthetic", "validation": "synthetic",
                "classes": list(CLASS_NAMES)}, out)
    return {"test_accuracy": round(acc, 4), "test_f1": round(f1, 4),
            "test_recall": round(rec, 4), "n_test_windows": int(te.sum()),
            "val_loss": round(best, 4), "checkpoint": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--out", default="runs/body_harmnet_synth.pt")
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    if a.smoke_test:
        r = run(epochs=2, out="runs/_smoke_body.pt")
        assert 0 <= r["test_accuracy"] <= 1
        print("PASS body.train smoke:", r)
        return
    print("SYNTHETIC body HARM-Net trained (NOT clinical):", run(epochs=a.epochs, out=a.out))


if __name__ == "__main__":
    main()

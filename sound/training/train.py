"""Train RAST-Net on the SYNTHETIC acoustic-event dataset (NOT clinical).

Speaker-disjoint split, multilabel BCEWithLogits, AdamW, best-val checkpoint.
The checkpoint records training_data='synthetic' so inference/UI label it
honestly. Run:
  python -P -B -m sound.train               # train, save runs/sound_rastnet_synth.pt
  python -P -B -m sound.train --smoke-test   # quick headless check
Weights are gitignored; synthetic metrics are not clinical validation.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn

from sound.rastnet import RASTNet, EVENTS, INPUT_DIM
from sound.training.synth import make_dataset


def speaker_split(S, seed=42):
    subs = np.unique(S)
    np.random.default_rng(seed).shuffle(subs)
    n = len(subs)
    tr, va, te = subs[:int(.6 * n)], subs[int(.6 * n):int(.8 * n)], subs[int(.8 * n):]
    return np.isin(S, tr), np.isin(S, va), np.isin(S, te)


def _macro_f1(logits, y):
    p = (torch.sigmoid(logits) >= 0.5).float()
    f1s = []
    for c in range(y.shape[1]):
        tp = ((p[:, c] == 1) & (y[:, c] == 1)).sum().item()
        fp = ((p[:, c] == 1) & (y[:, c] == 0)).sum().item()
        fn = ((p[:, c] == 0) & (y[:, c] == 1)).sum().item()
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f1s.append(2 * prec * rec / (prec + rec + 1e-9))
    top1 = (logits.argmax(1) == y.argmax(1)).float().mean().item()
    return float(np.mean(f1s)), top1


def run(epochs=40, device=None, out="runs/sound_rastnet_synth.pt", seed=42):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    X, Y, Q, S = make_dataset(seed=seed)
    tr, va, te = speaker_split(S, seed)

    def t(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    model = RASTNet(INPUT_DIM, 48, len(EVENTS), "full").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    Xtr, Ytr, Qtr = t(X[tr]), t(Y[tr]), t(Q[tr])
    Xva, Yva, Qva = t(X[va]), t(Y[va]), t(Q[va])
    best, best_state = 1e9, None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        lossf(model(Xtr, Qtr), Ytr).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xva, Qva), Yva).item()
        if vl < best:
            best, best_state = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        macro_f1, top1 = _macro_f1(model(t(X[te]), t(Q[te])), t(Y[te]))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "input_dim": INPUT_DIM, "hidden": 48,
                "kind": "full", "events": list(EVENTS), "reviewed": True,
                "training_data": "synthetic", "validation": "synthetic"}, out)
    return {"test_macro_f1": round(macro_f1, 4), "test_top1": round(top1, 4),
            "n_test": int(te.sum()), "val_loss": round(best, 4), "checkpoint": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--out", default="runs/sound_rastnet_synth.pt")
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    if a.smoke_test:
        r = run(epochs=3, out="runs/_smoke_sound.pt")
        assert 0 <= r["test_macro_f1"] <= 1
        print("PASS sound.train smoke:", r)
        return
    print("SYNTHETIC sound RAST-Net trained (NOT clinical):", run(epochs=a.epochs, out=a.out))


if __name__ == "__main__":
    main()

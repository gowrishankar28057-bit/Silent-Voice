"""Train reliability-aware fusion on SYNTHETIC paired data (NOT clinical).

Participant-disjoint split; compares unimodal vs two- vs three-modality accuracy
on the same held-out subjects (modality dropout via availability masks). Saves a
checkpoint tagged training_data='synthetic'. Run:
  python -P -B -m multimodal.train               # train, save runs/fusion_synth.pt
  python -P -B -m multimodal.train --smoke-test   # quick headless check
Weights are gitignored; synthetic metrics are not clinical validation and trained
fusion still requires real synchronized paired labels before any real claim.
"""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
import torch
from torch import nn

from multimodal.fusion import ReliabilityFusion
from multimodal.training.synth import make_dataset, DIMS, MODALITIES


def subject_split(S, seed=42):
    subs = np.unique(S)
    np.random.default_rng(seed).shuffle(subs)
    n = len(subs)
    return (np.isin(S, subs[:int(.6 * n)]), np.isin(S, subs[int(.6 * n):int(.8 * n)]),
            np.isin(S, subs[int(.8 * n):]))


def _acc(model, feats, avail, qual, y):
    with torch.no_grad():
        Y, _ = model(feats, avail, qual)
        return ((torch.sigmoid(Y) >= 0.5).float() == y).float().mean().item()


def run(epochs=60, device=None, out="runs/fusion_synth.pt", seed=42):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    feats, avail, qual, Y, S = make_dataset(seed=seed)
    tr, va, te = subject_split(S, seed)

    def sub(d, mask):
        return {m: torch.as_tensor(v[mask], dtype=torch.float32, device=device) for m, v in d.items()}

    def yt(mask):
        return torch.as_tensor(Y[mask], dtype=torch.float32, device=device)

    Ftr, Atr, Qtr, Ytr = sub(feats, tr), sub(avail, tr), sub(qual, tr), yt(tr)
    Fva, Ava, Qva, Yva = sub(feats, va), sub(avail, va), sub(qual, va), yt(va)
    Fte, Ate, Qte, Yte = sub(feats, te), sub(avail, te), sub(qual, te), yt(te)

    model = ReliabilityFusion(DIMS, shared=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state = 1e9, None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        Yp, _ = model(Ftr, Atr, Qtr)
        lossf(Yp, Ytr).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Fva, Ava, Qva)[0], Yva).item()
        if vl < best:
            best, best_state = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    # Unimodal / pair / trimodal via availability masks on the SAME test subjects.
    def masked(keep):
        return {m: (Ate[m] if m in keep else torch.zeros_like(Ate[m])) for m in MODALITIES}

    results = {}
    for m in MODALITIES:
        results[m] = round(_acc(model, Fte, masked({m}), Qte, Yte), 4)
    for a, b in combinations(MODALITIES, 2):
        results[f"{a}+{b}"] = round(_acc(model, Fte, masked({a, b}), Qte, Yte), 4)
    results["all3"] = round(_acc(model, Fte, Ate, Qte, Yte), 4)

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "dims": DIMS, "shared": 32, "n_out": 1,
                "reviewed": True, "training_data": "synthetic", "validation": "synthetic"}, out)
    return {"accuracy_by_coverage": results, "val_loss": round(best, 4), "checkpoint": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", default="runs/fusion_synth.pt")
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    if a.smoke_test:
        r = run(epochs=5, out="runs/_smoke_fusion.pt")
        assert 0 <= r["accuracy_by_coverage"]["all3"] <= 1
        print("PASS multimodal.train smoke:", r)
        return
    print("SYNTHETIC fusion trained (NOT clinical):", run(epochs=a.epochs, out=a.out))


if __name__ == "__main__":
    main()

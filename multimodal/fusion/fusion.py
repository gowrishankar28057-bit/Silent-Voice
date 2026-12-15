"""Reliability-aware fusion (PyTorch).

For modalities m in {face, body, sound} with projected evidence z_m, availability
a_m and quality q_m:
  alpha_m = a_m q_m exp(g(z_m)) / sum_j a_j q_j exp(g(z_j))
  Z = sum_m alpha_m z_m ;  Y = f(Z)
The softmax is stabilised and masked so missing/low-quality modalities get ~0
weight and an all-unavailable window never divides by zero. Correlated
camera-derived signals (face, body) share one capture but are projected
separately; do not double-count them upstream.

A TRAINED combined score requires synchronized paired observations with a shared
label, which do not exist here. FusionInference therefore returns 'unavailable'
unless a reviewed checkpoint is supplied -- it never averages unrelated scores.
"""
import torch
from torch import nn

MODALITIES = ("face", "body", "sound")                 # legacy live triad
MODALITIES_4 = ("face", "body", "sound", "spinal")     # four-way (replay/demo)
DEFAULT_DIMS_4 = {"face": 8, "body": 11, "sound": 6, "spinal": 8}
FUSION_VERSION = "2.0-fourway"
LIVE_SOURCES = ("live",)
REPLAY_SOURCES = ("recorded", "simulated")


def eligible_modalities(records, live_session=True):
    """Provenance-aware eligibility for fusion (NSTF_FORMULAS F1, master-prompt S3).

    `records`: {m: {"status","source","fresh"}}. Returns (eligible_list, dropped)
    where `dropped` maps each excluded modality to a reason. Rules:
      * exclude unavailable / stale / error;
      * a LIVE session fuses only live-source modalities and never spinal
        (simulated/recorded spinal must not enter a live patient assessment);
      * a REPLAY/demo session fuses recorded/simulated evidence and never a live
        patient stream -- the two are segregated, never mixed.
    This does not count correlated face/body twice (they are projected separately
    upstream); it only decides who is eligible."""
    allowed = LIVE_SOURCES if live_session else REPLAY_SOURCES
    eligible, dropped = [], {}
    for m, r in records.items():
        if not r or r.get("status") != "available":
            dropped[m] = "unavailable"
        elif not r.get("fresh", False):
            dropped[m] = "stale"
        elif live_session and m == "spinal":
            dropped[m] = "spinal excluded from live patient session"
        elif r.get("source") not in allowed:
            dropped[m] = f"source {r.get('source')!r} not eligible in " \
                         f"{'live' if live_session else 'replay'} session"
        else:
            eligible.append(m)
    return eligible, dropped


class ReliabilityFusion(nn.Module):
    def __init__(self, dims=None, shared=32, n_out=1):
        super().__init__()
        dims = dims or {"face": 8, "body": 11, "sound": 6}
        self.modalities = sorted(dims)
        self.proj = nn.ModuleDict({m: nn.Linear(d, shared) for m, d in dims.items()})
        self.gate = nn.Linear(shared, 1)
        self.head = nn.Linear(shared, n_out)

    def forward(self, feats, avail, qual):
        """feats: {m:[B,dim]}; avail,qual: {m:[B]} in [0,1]. Returns (Y[B], alpha{m:[B]})."""
        mods = self.modalities
        z = {m: self.proj[m](feats[m]) for m in mods}
        s = torch.stack([self.gate(z[m]).squeeze(-1) for m in mods], 0)   # [M,B]
        a = torch.stack([avail[m] * qual[m] for m in mods], 0)            # [M,B]
        s = s - s.max(dim=0, keepdim=True).values
        w = a * torch.exp(s)
        alpha = w / w.sum(dim=0, keepdim=True).clamp_min(1e-6)            # [M,B]
        Z = sum(alpha[i].unsqueeze(-1) * z[m] for i, m in enumerate(mods))
        Y = self.head(Z).squeeze(-1)
        return Y, {m: alpha[i] for i, m in enumerate(mods)}


class FusionInference:
    """Emits a learned combined score ONLY with a reviewed checkpoint AND enough
    modality coverage; otherwise 'unavailable'."""

    def __init__(self, checkpoint=None, min_coverage=0.6, device="cpu"):
        self.min_coverage = min_coverage
        self.device = device
        self.available = False
        self.validation = None
        self.model = None
        self.modalities = MODALITIES                 # legacy default
        self.version = None
        if checkpoint is not None:
            c = checkpoint if isinstance(checkpoint, dict) else torch.load(
                checkpoint, map_location=device, weights_only=True)
            if c.get("reviewed") is True and "state_dict" in c:
                dims = c.get("dims")
                m = ReliabilityFusion(dims, c.get("shared", 32), c.get("n_out", 1))
                m.load_state_dict(c["state_dict"])
                self.model = m.to(device).eval()
                self.validation = c.get("validation")
                self.modalities = tuple(sorted(dims)) if dims else MODALITIES
                self.version = c.get("version", FUSION_VERSION)
                self.available = True

    @torch.no_grad()
    def predict(self, feats, avail, qual, coverage):
        if not self.available:
            return {"status": "unavailable", "prediction": None, "weights": None,
                    "reason": "no synchronized paired labels; trained fusion unavailable"}
        if not feats:
            return {"status": "unavailable", "prediction": None, "weights": None,
                    "reason": "no aligned modality features to fuse"}
        if coverage < self.min_coverage:
            return {"status": "unavailable", "prediction": None, "weights": None,
                    "reason": f"coverage {coverage:.2f} below gate"}
        def t(d):
            return {k: torch.as_tensor(v, dtype=torch.float32, device=self.device) for k, v in d.items()}
        Y, alpha = self.model(t(feats), t(avail), t(qual))
        return {"status": "available", "prediction": float(torch.sigmoid(Y).mean()),
                "validation": self.validation,
                "weights": {m: round(float(a.mean()), 4) for m, a in alpha.items()}}


if __name__ == "__main__":
    B = 1
    feats = {"face": torch.randn(B, 8), "body": torch.randn(B, 11), "sound": torch.randn(B, 6)}
    ones = {m: torch.ones(B) for m in MODALITIES}
    zeros = {m: torch.zeros(B) for m in MODALITIES}
    net = ReliabilityFusion()
    with torch.no_grad():
        Y, alpha = net(feats, ones, ones)
        tot = sum(float(a) for a in alpha.values())
        assert abs(tot - 1.0) < 1e-5, tot
        Y0, a0 = net(feats, zeros, ones)          # all unavailable -> no div0
        assert torch.isfinite(Y0).all()
    assert FusionInference().predict(feats, ones, ones, 1.0)["status"] == "unavailable"
    ck = {"state_dict": net.state_dict(), "dims": {"face": 8, "body": 11, "sound": 6},
          "shared": 32, "n_out": 1, "reviewed": True}
    inf = FusionInference(ck)
    assert inf.predict(feats, ones, ones, 1.0)["status"] == "available"
    assert inf.predict(feats, ones, ones, 0.1)["status"] == "unavailable"
    assert set(inf.modalities) == set(MODALITIES)                 # legacy 3-way loads

    # four-way fusion (replay/demo) with spinal
    net4 = ReliabilityFusion(DEFAULT_DIMS_4)
    f4 = {m: torch.randn(1, d) for m, d in DEFAULT_DIMS_4.items()}
    o4 = {m: torch.ones(1) for m in MODALITIES_4}
    with torch.no_grad():
        _, a4 = net4(f4, o4, o4)
    assert abs(sum(float(a) for a in a4.values()) - 1.0) < 1e-5
    ck4 = {"state_dict": net4.state_dict(), "dims": DEFAULT_DIMS_4, "shared": 32,
           "n_out": 1, "reviewed": True, "version": FUSION_VERSION}
    assert set(FusionInference(ck4).modalities) == set(MODALITIES_4)

    # provenance segregation: simulated spinal excluded from a LIVE session
    live_recs = {"face": {"status": "available", "source": "live", "fresh": True},
                 "body": {"status": "available", "source": "live", "fresh": True},
                 "sound": {"status": "unavailable", "source": "live", "fresh": False},
                 "spinal": {"status": "available", "source": "simulated", "fresh": True}}
    elig, dropped = eligible_modalities(live_recs, live_session=True)
    assert elig == ["face", "body"] and "spinal" in dropped and "sound" in dropped
    # replay session: simulated spinal eligible, a live stream is not
    rep_recs = {"spinal": {"status": "available", "source": "simulated", "fresh": True},
                "face": {"status": "available", "source": "live", "fresh": True}}
    elig2, dropped2 = eligible_modalities(rep_recs, live_session=False)
    assert elig2 == ["spinal"] and "face" in dropped2
    print("PASS fusion  alpha_sum=%.4f  4way=%s" % (tot, ",".join(MODALITIES_4)))

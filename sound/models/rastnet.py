"""S4/S5/S6 - RAST-Net streaming acoustic-event candidate and baselines (PyTorch).

Input is a sequence of Log-Mel frames (64) over the 2 s window. A causal GRU with
quality-weighted attention maps the window to one sigmoid score per supported
event (independent multilabel). q_t = m_valid * q_noise * q_clipping gates each
frame; the softmax is masked and never divides by zero. Baselines (linear,
gru_mean, attention, full) share the interface for honest comparison.

These are UNTRAINED candidates with NO bundled pain/event labels and no licensed
pretrained encoder available, so RASTNetInference returns 'unavailable' rather
than a learned score unless a reviewed checkpoint is supplied. Attribution
(who/what produced the sound) defaults to 'unknown'. Scores are not pain
probabilities and loudness is not evidence of pain.
"""
import torch
from torch import nn
from sound.features import N_MELS

EVENTS = ("groan", "cry", "whimper", "grunt", "speech", "laughter", "cough", "scream")
INPUT_DIM = N_MELS
KINDS = ("full", "linear", "gru_mean", "attention")


def _masked_softmax(e, q):
    e = e - e.max(dim=1, keepdim=True).values
    w = q * torch.exp(e)
    return w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)


class RASTNet(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden=48, n_events=len(EVENTS), kind="full"):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind}")
        self.kind = kind
        if kind == "linear":
            self.rnn = None
            self.proj = nn.Linear(input_dim, hidden)
        else:
            self.rnn = nn.GRU(input_dim, hidden, batch_first=True)
        if kind in ("full", "attention"):
            self.att_w = nn.Linear(hidden, hidden)
            self.att_v = nn.Linear(hidden, 1, bias=False)
        self.head = nn.Linear(hidden, n_events)

    def forward(self, x, q=None):
        """x: [B,T,64]; q: [B,T] in [0,1]. Returns per-event logits [B,E]."""
        if x.dim() != 3:
            raise ValueError("x must be [B,T,64]")
        if q is None:
            q = x.new_ones(x.shape[:2])
        if self.kind == "linear":
            h = torch.tanh(self.proj(x))
        else:
            h, _ = self.rnn(x)
        if self.kind in ("full", "attention"):
            e = self.att_v(torch.tanh(self.att_w(h))).squeeze(-1)
            qq = q if self.kind == "full" else torch.ones_like(q)
            alpha = _masked_softmax(e, qq).unsqueeze(-1)
            c = (alpha * h).sum(dim=1)
        else:
            c = h.mean(dim=1)
        return self.head(c)


class RASTNetInference:
    """Runtime wrapper. Learned scores ONLY with a reviewed checkpoint
    (state_dict, input_dim, hidden, kind, events, reviewed=True). Otherwise
    status='unavailable'. Gates on mean quality and all-zero masks."""

    def __init__(self, checkpoint=None, min_quality=0.3, device="cpu"):
        self.min_quality = min_quality
        self.device = device
        self.available = False
        self.validation = None
        self.events = EVENTS
        self.model = None
        if checkpoint is not None:
            c = checkpoint if isinstance(checkpoint, dict) else torch.load(
                checkpoint, map_location=device, weights_only=True)
            if c.get("reviewed") is True and "state_dict" in c:
                self.events = tuple(c.get("events", EVENTS))
                m = RASTNet(c.get("input_dim", INPUT_DIM), c.get("hidden", 48),
                            len(self.events), c.get("kind", "full"))
                m.load_state_dict(c["state_dict"])
                self.model = m.to(device).eval()
                self.validation = c.get("validation")
                self.available = True

    @torch.no_grad()
    def predict(self, x, q=None, attribution="unknown"):
        if not self.available:
            return {"status": "unavailable", "scores": None, "attribution": attribution,
                    "reason": "no reviewed RAST-Net checkpoint (and no pretrained encoder)"}
        xt = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        if xt.dim() == 2:
            xt = xt[None]
        qt = None if q is None else torch.as_tensor(q, dtype=torch.float32, device=self.device).reshape(xt.shape[:2])
        meanq = 1.0 if qt is None else float(qt.mean())
        if meanq < self.min_quality or (qt is not None and float(qt.sum()) == 0.0):
            return {"status": "unavailable", "scores": None, "attribution": attribution,
                    "reason": f"insufficient input quality {meanq:.2f}"}
        probs = torch.sigmoid(self.model(xt, qt)).mean(0).tolist()
        return {"status": "available", "attribution": attribution,
                "validation": self.validation,
                "scores": {e: round(float(p), 4) for e, p in zip(self.events, probs)}}


if __name__ == "__main__":
    x = torch.randn(2, 32, INPUT_DIM)
    q = torch.rand(2, 32)
    for k in KINDS:
        y = RASTNet(kind=k)(x, q)
        assert y.shape == (2, len(EVENTS)) and torch.isfinite(y).all(), k
    assert RASTNet(kind="full")(x, torch.zeros(2, 32)).isfinite().all()  # no div0
    assert RASTNetInference().predict(x[0], q[0])["status"] == "unavailable"
    m = RASTNet()
    ck = {"state_dict": m.state_dict(), "input_dim": INPUT_DIM, "hidden": 48,
          "kind": "full", "events": EVENTS, "reviewed": True}
    inf = RASTNetInference(ck)
    assert inf.predict(x[0], torch.ones(32))["status"] == "available"
    assert inf.predict(x[0], torch.zeros(32))["status"] == "unavailable"
    print("PASS sound.rastnet  events=%d  kinds=%s" % (len(EVENTS), ",".join(KINDS)))

"""B7 - HARM-Net v2.0 temporal candidate and baselines (PyTorch).

x_B(t) = [B_hat, R_hat, D, V, A, F, E, I, G, Q, validity_mask ...]. A compact
causal GRU with quality-weighted attention maps a window to one score for an
INDEPENDENTLY LABELLED motion event:
  h_t = GRU(x_t, h_{t-1});  e_t = w^T tanh(W h_t + b)
  alpha_t = q_t exp(e_t) / sum_j q_j exp(e_j);  c = sum_t alpha_t h_t
  Y = sigmoid(W_B c + b_B)
Baselines (mean, gru_last, lstm, attention) share the interface for honest
comparison. These are UNTRAINED candidates: HARMNetInference refuses to emit a
learned score without a reviewed trained checkpoint, returning 'unavailable'
instead of a random prediction. No abdominal-motion or pain labels are bundled.
"""
import torch
from torch import nn

FEATURE_NAMES = ("B_hat", "R_hat", "D", "V", "A", "F", "E", "I", "G", "Q", "valid")
INPUT_DIM = len(FEATURE_NAMES)
KINDS = ("harmnet", "mean", "gru_last", "lstm", "attention")


def _masked_softmax(e, q):
    # q in [0,1] gates each step; stable softmax that never divides by zero.
    e = e - e.max(dim=1, keepdim=True).values
    w = q * torch.exp(e)
    denom = w.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return w / denom


class HARMNet(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden=48, kind="harmnet"):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind}")
        self.kind = kind
        self.hidden = hidden
        if kind == "lstm":
            self.rnn = nn.LSTM(input_dim, hidden, batch_first=True)
        elif kind == "mean":
            self.rnn = None
            self.proj = nn.Linear(input_dim, hidden)
        else:
            self.rnn = nn.GRU(input_dim, hidden, batch_first=True)
        if kind in ("harmnet", "attention"):
            self.att_w = nn.Linear(hidden, hidden)
            self.att_v = nn.Linear(hidden, 1, bias=False)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, q=None):
        """x: [B,T,F]; q: [B,T] quality in [0,1] (defaults to ones). Returns logit [B]."""
        if x.dim() != 3:
            raise ValueError("x must be [B,T,F]")
        if q is None:
            q = x.new_ones(x.shape[:2])
        if self.kind == "mean":
            h = torch.tanh(self.proj(x))
        else:
            h, _ = self.rnn(x)
        if self.kind in ("harmnet", "attention"):
            e = self.att_v(torch.tanh(self.att_w(h))).squeeze(-1)   # [B,T]
            qq = q if self.kind == "harmnet" else torch.ones_like(q)
            alpha = _masked_softmax(e, qq).unsqueeze(-1)            # [B,T,1]
            c = (alpha * h).sum(dim=1)
        else:  # gru_last / lstm / mean -> last step (mean already pooled per step)
            c = h[:, -1, :] if self.kind != "mean" else h.mean(dim=1)
        return self.head(c).squeeze(-1)


class HARMNetInference:
    """Runtime wrapper. Emits a learned score ONLY with a reviewed checkpoint
    (dict: state_dict, input_dim, hidden, kind, reviewed=True, target). Otherwise
    status='unavailable'. Also gates on window quality and coverage."""

    def __init__(self, checkpoint=None, min_quality=0.3, min_coverage=0.6, device="cpu"):
        self.min_quality = min_quality
        self.min_coverage = min_coverage
        self.device = device
        self.available = False
        self.target = None
        self.validation = None
        self.model = None
        if checkpoint is not None:
            c = checkpoint if isinstance(checkpoint, dict) else torch.load(
                checkpoint, map_location=device, weights_only=True)
            if c.get("reviewed") is True and "state_dict" in c:
                m = HARMNet(c.get("input_dim", INPUT_DIM), c.get("hidden", 48), c.get("kind", "harmnet"))
                m.load_state_dict(c["state_dict"])
                self.model = m.to(device).eval()
                self.target = c.get("target")
                self.validation = c.get("validation")
                self.available = True

    @torch.no_grad()
    def predict(self, x, q=None, coverage=1.0):
        if not self.available:
            return {"status": "unavailable", "prediction": None,
                    "reason": "no reviewed HARM-Net checkpoint"}
        xt = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        if xt.dim() == 2:
            xt = xt[None]
        qt = None if q is None else torch.as_tensor(q, dtype=torch.float32, device=self.device).reshape(xt.shape[:2])
        meanq = 1.0 if qt is None else float(qt.mean())
        if meanq < self.min_quality or coverage < self.min_coverage:
            return {"status": "unavailable", "prediction": None,
                    "reason": f"quality {meanq:.2f}/coverage {coverage:.2f} below gate"}
        prob = float(torch.sigmoid(self.model(xt, qt)).mean())
        return {"status": "available", "prediction": prob, "target": self.target,
                "validation": self.validation}


if __name__ == "__main__":
    x = torch.randn(2, 20, INPUT_DIM)
    q = torch.rand(2, 20)
    for k in KINDS:
        y = HARMNet(kind=k)(x, q)
        assert y.shape == (2,) and torch.isfinite(y).all(), k
    # Untrained -> unavailable, never a random number.
    assert HARMNetInference().predict(x[0], q[0])["status"] == "unavailable"
    # With a (randomly initialised but 'reviewed') checkpoint the wrapper runs,
    # and still gates on low quality.
    m = HARMNet()
    ckpt = {"state_dict": m.state_dict(), "input_dim": INPUT_DIM, "hidden": 48,
            "kind": "harmnet", "reviewed": True, "target": "demo_event"}
    inf = HARMNetInference(ckpt)
    assert inf.predict(x[0], torch.ones(20))["status"] == "available"
    assert inf.predict(x[0], torch.zeros(20))["status"] == "unavailable"
    print("PASS harmnet  kinds=%s" % (",".join(KINDS)))

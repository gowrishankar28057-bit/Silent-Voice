"""S6-S10 NSTF-Net (locked initial candidate) + classical baseline (PyTorch/NumPy).

  S6 Spatial     H_s = W_s Z + b_s   (1x1 Conv1D, 37 -> 16)      [B,37,500]->[B,16,500]
  S7 Temporal    H_k = GELU(Conv1D_k(H_s)), k in {5,15,31}, 16ch each, same pad;
                 concat -> [B,48,500]; AvgPool/4 -> [B,48,125]; transpose [B,125,48]
  S8 GRU         32 hidden, zero init (PyTorch reset convention)  -> [B,125,32]
  S9 Attention   e_t = v^T tanh(W_a h_t + b_a); alpha = softmax over VALID t;
                 H = sum alpha_t h_t in R^32 (mask invalid; all-invalid -> abstain)
  S10 Head       l = W2 Dropout_0.3(GELU(W1 H + b1)) + b2  (32->16->1); p = sigma(l)

Output is an EXPERIMENTAL response-class probability only with a reviewed
checkpoint trained on genuine evoked-response/control labels. Logits feed
BCEWithLogitsLoss (AdamW decoupled weight decay; no redundant L2). A classical
logistic baseline on band-power + spatial features must be compared before the
neural model is accepted. This is NOT a pain classifier and the stimulus region
is not model-localized anatomy.
"""
import numpy as np
import torch
from torch import nn

N_CHANNELS = 37          # confirm against the manifest; adapter validates a schema
N_SAMPLES = 500
POOL = 4
KERNELS = (5, 15, 31)


def _masked_softmax(e, mask):
    e = e - e.max(dim=1, keepdim=True).values
    w = torch.exp(e) * mask
    return w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)


class NSTFNet(nn.Module):
    def __init__(self, n_channels=N_CHANNELS, spatial=16, temporal=16,
                 hidden=32, head=16, dropout=0.3, kernels=KERNELS):
        super().__init__()
        self.n_channels = n_channels
        self.spatial = nn.Conv1d(n_channels, spatial, kernel_size=1)          # S6
        self.temporal = nn.ModuleList(                                        # S7
            [nn.Conv1d(spatial, temporal, kernel_size=k, padding=k // 2) for k in kernels])
        self.pool = nn.AvgPool1d(POOL)
        concat = temporal * len(kernels)
        self.gru = nn.GRU(concat, hidden, batch_first=True)                   # S8
        self.att_w = nn.Linear(hidden, hidden)                               # S9
        self.att_v = nn.Linear(hidden, 1, bias=False)
        self.head = nn.Sequential(                                            # S10
            nn.Linear(hidden, head), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(head, 1))

    def forward(self, z, mask=None, return_attention=False):
        """z: [B, C, T]; mask: [B, T//POOL] of valid steps (1/0). Returns logits
        [B] (use for BCEWithLogitsLoss)."""
        if z.dim() != 3:
            raise ValueError("z must be [B, C, T]")
        if z.shape[1] != self.n_channels:
            raise ValueError(f"expected {self.n_channels} channels, got {z.shape[1]}")
        hs = self.spatial(z)                                                  # [B,16,T]
        ht = torch.cat([torch.nn.functional.gelu(c(hs)) for c in self.temporal], dim=1)
        ht = self.pool(ht).transpose(1, 2)                                    # [B,T/4,48]
        h, _ = self.gru(ht)                                                   # [B,T/4,32]
        tp = h.shape[1]
        if mask is None:
            mask = h.new_ones(h.shape[0], tp)
        e = self.att_v(torch.tanh(self.att_w(h))).squeeze(-1)                 # [B,T/4]
        alpha = _masked_softmax(e, mask)
        ctx = (alpha.unsqueeze(-1) * h).sum(dim=1)                            # [B,32]
        logits = self.head(ctx).squeeze(-1)                                   # [B]
        if return_attention:
            return logits, alpha
        return logits

    def n_parameters(self):
        return int(sum(p.numel() for p in self.parameters()))


class ClassicalBaseline:
    """Regularized logistic regression on band-power + spatial-variance features
    (NumPy, L2 via gradient descent). The honest comparator the neural model must
    beat before it is accepted. Fit on TRAIN folds only."""

    def __init__(self, l2=1e-2, lr=0.1, epochs=300):
        self.l2, self.lr, self.epochs = l2, lr, epochs
        self.w = None
        self.b = 0.0
        self.mu = None
        self.sd = None

    def fit(self, feats, y):
        x = np.asarray(feats, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        xn = (x - self.mu) / self.sd
        n, d = xn.shape
        self.w = np.zeros(d)
        self.b = 0.0
        for _ in range(self.epochs):
            p = 1.0 / (1.0 + np.exp(-(xn @ self.w + self.b)))
            g = p - y
            self.w -= self.lr * (xn.T @ g / n + self.l2 * self.w)
            self.b -= self.lr * g.mean()
        return self

    def predict_proba(self, feats):
        x = (np.asarray(feats, dtype=np.float64) - self.mu) / self.sd
        return 1.0 / (1.0 + np.exp(-(x @ self.w + self.b)))


class NSTFNetInference:
    """Runtime wrapper. Emits a learned response-class probability ONLY with a
    reviewed checkpoint (state_dict, n_channels, reviewed=True, validation,
    plus train-fit mu/sigma for S4). Otherwise status='unavailable'. Abstains on
    an all-invalid mask."""

    def __init__(self, checkpoint=None, device="cpu"):
        self.device = device
        self.available = False
        self.validation = None
        self.model = None
        self.n_channels = N_CHANNELS
        if checkpoint is not None:
            c = checkpoint if isinstance(checkpoint, dict) else torch.load(
                checkpoint, map_location=device, weights_only=True)
            if c.get("reviewed") is True and "state_dict" in c:
                self.n_channels = c.get("n_channels", N_CHANNELS)
                m = NSTFNet(n_channels=self.n_channels, hidden=c.get("hidden", 32))
                m.load_state_dict(c["state_dict"])
                self.model = m.to(device).eval()
                self.validation = c.get("validation")
                self.available = True

    @torch.no_grad()
    def predict(self, z, mask=None, source="recorded"):
        if not self.available:
            return {"status": "unavailable", "prediction": None, "source": source,
                    "reason": "no reviewed NSTF-Net checkpoint (genuine evoked/control labels required)"}
        zt = torch.as_tensor(z, dtype=torch.float32, device=self.device)
        if zt.dim() == 2:
            zt = zt[None]
        mt = None
        if mask is not None:
            mt = torch.as_tensor(mask, dtype=torch.float32, device=self.device)
            if mt.dim() == 1:
                mt = mt[None]
            if float(mt.sum()) == 0.0:
                return {"status": "unavailable", "prediction": None, "source": source,
                        "reason": "all time steps invalid; abstaining"}
        logits = self.model(zt, mt)
        prob = float(torch.sigmoid(logits).mean())
        return {"status": "available", "source": source,
                "prediction": {"target": "experimental_response_class",
                               "scale": "probability[0,1]", "value": round(prob, 4)},
                "validation": self.validation}


if __name__ == "__main__":
    B = 2
    z = torch.randn(B, N_CHANNELS, N_SAMPLES)
    net = NSTFNet()
    with torch.no_grad():
        logits, alpha = net(z, return_attention=True)
        assert logits.shape == (B,) and torch.isfinite(logits).all()
        assert abs(float(alpha[0].sum()) - 1.0) < 1e-5             # attention sums to 1
        # masked attention: zero-out late steps -> weight only on valid region
        tp = alpha.shape[1]
        mask = torch.ones(B, tp); mask[:, tp // 2:] = 0
        _, a2 = net(z, mask, return_attention=True)
        assert float(a2[0, tp // 2:].sum()) < 1e-5
    # backward works
    net(z).sum().backward()
    # classical baseline separates a trivial 2-class feature set
    rng = np.random.default_rng(0)
    f0 = rng.normal(0, 1, (40, 3)); f1 = rng.normal(2, 1, (40, 3))
    X = np.vstack([f0, f1]); y = np.r_[np.zeros(40), np.ones(40)]
    base = ClassicalBaseline().fit(X, y)
    acc = ((base.predict_proba(X) > 0.5) == y).mean()
    assert acc > 0.9, acc
    # untrained inference abstains; reviewed checkpoint predicts
    assert NSTFNetInference().predict(z[0])["status"] == "unavailable"
    ck = {"state_dict": net.state_dict(), "n_channels": N_CHANNELS, "hidden": 32,
          "reviewed": True, "validation": "synthetic"}
    inf = NSTFNetInference(ck)
    assert inf.predict(z[0])["status"] == "available"
    assert inf.predict(z[0], mask=np.zeros(tp))["status"] == "unavailable"
    print("PASS spinal.nstfnet  params=%d  attention/mask/baseline/gate ok" % net.n_parameters())

"""B2/B3 - optical-flow motion, reference subtraction and signed expansion.

Dense flow v(i,t) (px/frame) is reduced inside the abdominal ROI to:
  M(t)  = quality-weighted mean |v_rel|            (nonnegative magnitude)
  E(t)  = mean divergence(v_rel) in the ROI        (signed expansion proxy)
with v_rel = v - v_ref, v_ref the median flow of a stable non-abdominal band
(shoulders), so whole-body/camera motion is removed. Displacement D(t) is a
bounded, drift-corrected integral of the SIGNED velocity (never of |v|), with
V, A its causal derivatives. The signed-expansion helpers are pure numpy; the
Farneback wrapper needs OpenCV.
"""
import numpy as np


def signed_expansion(flow, mask=None):
    """flow: H x W x 2 (u=dx, v=dy). Returns (E, M): mean divergence and mean
    magnitude over `mask` (bool H x W) or the whole field."""
    f = np.asarray(flow, float)
    if f.ndim != 3 or f.shape[2] != 2:
        raise ValueError("flow must be H x W x 2")
    u, v = f[..., 0], f[..., 1]
    du_dx = np.gradient(u, axis=1)
    dv_dy = np.gradient(v, axis=0)
    div = du_dx + dv_dy
    mag = np.hypot(u, v)
    if mask is not None:
        m = np.asarray(mask, bool)
        if m.shape != div.shape or not m.any():
            return 0.0, 0.0
        return float(div[m].mean()), float(mag[m].mean())
    return float(div.mean()), float(mag.mean())


def reference_subtract(flow, ref_mask):
    """Subtract the median flow vector of `ref_mask` (stable region) from the
    whole field, removing shared camera/whole-body motion."""
    f = np.asarray(flow, float).copy()
    m = np.asarray(ref_mask, bool)
    if m.any():
        ref = np.array([np.median(f[..., 0][m]), np.median(f[..., 1][m])])
        f -= ref
    return f


class SignedMotion:
    """Causal bounded integrator: E(t) -> displacement D, velocity V, accel A.

    D uses a leaky integrator (decay) with hard clipping for drift control, so a
    biased expansion signal cannot wind up unbounded. History resets on a frame
    gap so stale motion never leaks across a tracking break.
    """

    def __init__(self, decay=0.98, bound=5.0, gap=0.35):
        self.decay = decay
        self.bound = bound
        self.gap = gap
        self.reset()

    def reset(self):
        self.D = 0.0
        self.V = 0.0
        self.last_t = None

    def update(self, E, t):
        if self.last_t is None:
            self.last_t = t
            self.D = 0.0
            self.V = 0.0
            return {"D": 0.0, "V": 0.0, "A": 0.0, "status": "warmup"}
        dt = t - self.last_t
        if dt <= 0 or dt > self.gap:
            self.reset()
            self.last_t = t
            return {"D": 0.0, "V": 0.0, "A": 0.0, "status": "reset"}
        new_D = float(np.clip(self.decay * self.D + E * dt, -self.bound, self.bound))
        new_V = (new_D - self.D) / dt
        A = (new_V - self.V) / dt
        self.D, self.V, self.last_t = new_D, new_V, t
        return {"D": new_D, "V": new_V, "A": float(A), "status": "available"}


class FarnebackFlow:
    """Thin OpenCV Farneback wrapper (grayscale in, H x W x 2 out). Imported
    lazily so the signed-expansion math stays usable without OpenCV."""

    def __init__(self):
        import cv2
        self._cv2 = cv2
        self.prev = None

    def reset(self):
        self.prev = None

    def __call__(self, gray):
        cv2 = self._cv2
        g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        if self.prev is None or self.prev.shape != g.shape:
            self.prev = g
            return None
        flow = cv2.calcOpticalFlowFarneback(self.prev, g, None,
                                            0.5, 3, 15, 3, 5, 1.2, 0)
        self.prev = g
        return flow


if __name__ == "__main__":
    H = W = 40
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    cy, cx = H / 2, W / 2
    expand = np.stack([(xx - cx), (yy - cy)], axis=-1) * 0.1   # outward field
    E_pos, M = signed_expansion(expand)
    E_neg, _ = signed_expansion(-expand)
    assert E_pos > 0 and E_neg < 0 and M > 0, (E_pos, E_neg, M)
    sm = SignedMotion()
    sm.update(0.0, 0.0)
    out = None
    for i in range(1, 6):
        out = sm.update(0.5, 0.1 * i)   # steady expansion
    assert out["status"] == "available" and out["D"] > 0
    g = SignedMotion()
    g.update(0.0, 0.0)
    assert g.update(1.0, 10.0)["status"] == "reset"  # big gap resets
    print("PASS flow  E_expand=%.3f  E_contract=%.3f" % (E_pos, E_neg))

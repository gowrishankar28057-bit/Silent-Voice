"""B5 - protective hand-near-abdomen proximity (pure numpy).

d(r,t) = min over valid wrists of ||P(wrist) - P(region_r)|| in torso-normalized
units; G(r,t) = exp(-d^2 / (2 sigma_r^2)). A high G is a hand-near-region
*observation*, not proof of physical contact or of pain. Regions with no visible
wrist/landmark return 'unavailable'.
"""
import numpy as np

DEFAULT_SIGMA = 0.18  # torso-normalized width of the proximity kernel


def proximity(wrists, region_point, sigma=DEFAULT_SIGMA):
    """wrists: iterable of 2-D points (torso-normalized) or empty.
    region_point: 2-D point (torso-normalized) or None if the region is not visible.
    Returns (G, d) with G in [0,1]; (None, None) if unavailable.
    """
    if region_point is None:
        return None, None
    region = np.asarray(region_point, float)
    pts = [np.asarray(w, float) for w in (wrists or []) if w is not None]
    pts = [w for w in pts if w.shape == (2,) and np.isfinite(w).all()]
    if not pts or not np.isfinite(region).all():
        return None, None
    d = float(min(np.linalg.norm(w - region) for w in pts))
    g = float(np.exp(-d * d / (2.0 * sigma * sigma)))
    return g, d


class ProximityTracker:
    """Temporal persistence: a sustained hand-near observation over several frames
    is more trustworthy than a single frame, but still not contact or pain."""

    def __init__(self, sigma=DEFAULT_SIGMA, keep=6, gap=0.85, threshold=0.6):
        self.sigma = sigma
        self.keep = keep
        self.gap = gap
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.recent = []
        self.last_t = None

    def update(self, wrists, region_point, t):
        if self.last_t is not None and (t - self.last_t > self.gap or t <= self.last_t):
            self.reset()
        self.last_t = t
        g, d = proximity(wrists, region_point, self.sigma)
        self.recent = (self.recent + [g if g is not None else 0.0])[-self.keep:]
        persistent = len(self.recent) >= 3 and sum(v >= self.threshold for v in self.recent) >= 3
        status = "available" if g is not None else "unavailable"
        return {"status": status, "proximity": g, "distance": d, "persistent": bool(persistent)}


if __name__ == "__main__":
    g_near, d_near = proximity([[0.02, 0.70]], [0.0, 0.72])
    g_far, _ = proximity([[0.9, -0.5]], [0.0, 0.72])
    assert g_near is not None and g_near > 0.9 and g_far < 0.05, (g_near, g_far)
    assert proximity([], [0, 0.72]) == (None, None)
    assert proximity([[0, 0]], None) == (None, None)
    tr = ProximityTracker()
    for i in range(4):
        out = tr.update([[0.01, 0.71]], [0.0, 0.72], 0.1 * i)
    assert out["persistent"] and out["status"] == "available"
    print("PASS proximity  G_near=%.3f  G_far=%.3f" % (g_near, g_far))

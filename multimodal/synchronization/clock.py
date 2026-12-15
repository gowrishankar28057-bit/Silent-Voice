"""Common-clock synchronization for modality observation records.

One monotonic clock owns time. Each modality pushes (timestamp, record); the
synchronizer reports, for a query time, the latest record per modality with its
age and a staleness flag, plus overall coverage. Bounded buffers prevent
unbounded growth. Subject association is single-subject here and passed through;
cross-subject handling is out of scope until a camera supplies identities.
"""
import time
from collections import deque

MODALITIES = ("face", "body", "sound")                 # live camera+mic session
MODALITIES_4 = ("face", "body", "sound", "spinal")     # recorded/simulated replay session


class Synchronizer:
    def __init__(self, max_staleness=0.4, maxlen=64, subject="session-local"):
        self.max_staleness = max_staleness
        self.maxlen = maxlen
        self.subject = subject
        self.channels = {}

    def add(self, modality, record, t=None):
        t = time.monotonic() if t is None else t
        self.channels.setdefault(modality, deque(maxlen=self.maxlen)).append((t, record))
        return t

    def latest(self, modality):
        dq = self.channels.get(modality)
        return dq[-1] if dq else None

    def aligned(self, now=None, expected=MODALITIES):
        now = time.monotonic() if now is None else now
        out = {}
        for m in expected:
            dq = self.channels.get(m)
            if dq:
                t, rec = dq[-1]
                age = now - t
                out[m] = {"record": rec, "age_s": round(age, 4),
                          "stale": age > self.max_staleness}
            else:
                out[m] = {"record": None, "age_s": None, "stale": True}
        return out

    def coverage(self, now=None, expected=MODALITIES):
        a = self.aligned(now, expected)
        fresh = sum(1 for m in expected if a[m]["record"] is not None and not a[m]["stale"])
        return fresh / len(expected)


if __name__ == "__main__":
    s = Synchronizer(max_staleness=0.4)
    s.add("face", {"status": "available"}, t=10.0)
    s.add("body", {"status": "available"}, t=10.1)
    s.add("sound", {"status": "available"}, t=9.0)   # old
    a = s.aligned(now=10.2)
    assert a["face"]["stale"] is False and a["sound"]["stale"] is True, a
    assert abs(s.coverage(now=10.2) - 2 / 3) < 1e-9
    assert s.aligned(now=10.2)["face"]["record"]["status"] == "available"
    print("PASS clock  coverage=%.2f" % s.coverage(now=10.2))

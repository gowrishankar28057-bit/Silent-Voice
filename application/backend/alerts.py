"""Alert state machine (NSTF_FORMULAS F2). Pure-python, deterministic, testable.

Persistence + dedupe + cooldown + acknowledge:
  p_bar_t = beta p_t + (1-beta) p_bar_{t-1}      (reset on stale/invalid)
  E_t     = valid_model_and_provenance AND valid_quality AND p_bar_t >= tau
  d_t     = d_{t-1}+1 if E_t else 0
  A_t     = 1[ d_t >= K AND not_duplicate(event_id) AND cooldown_elapsed ]

An alert is a SIMULATION alert in the demo (scenario-rule driven, not a trained
clinical score). 'Normal' = no active alert, NOT pain-free. Missing evidence =>
unavailable, never a negative finding. No learned alert is raised when trained
inference is unavailable -- the demo path is explicitly labelled.
"""
import time

# Explicit decision-engine states (master-prompt section 12).
MONITORING = "MONITORING"
EVALUATING = "EVALUATING"
ALERT_ACTIVE = "ALERT_ACTIVE"
ACKNOWLEDGED = "ACKNOWLEDGED"
UNAVAILABLE = "UNAVAILABLE"
STATES = (MONITORING, EVALUATING, ALERT_ACTIVE, ACKNOWLEDGED, UNAVAILABLE)


class AlertEngine:
    def __init__(self, tau=0.5, beta=0.6, persistence_k=3, cooldown_s=10.0,
                 clock=time.monotonic):
        self.tau = tau
        self.beta = beta
        self.k = persistence_k
        self.cooldown_s = cooldown_s
        self._clock = clock
        self.p_bar = 0.0
        self.d = 0
        self.state = MONITORING
        self._last_alert_t = -1e18
        self._seen_events = set()
        self._alerts = []          # history (most recent last)
        self._seq = 0

    def reset_stream(self):
        """Reset smoothing/persistence on a stale session or invalid input."""
        self.p_bar = 0.0
        self.d = 0

    def _settle_state(self):
        """Derive the explicit state from the current evidence/alert status."""
        if self.active() is not None:
            self.state = ALERT_ACTIVE
        elif self.d >= self.k:
            self.state = ALERT_ACTIVE          # raised but immediately acknowledged edge
        elif self.d > 0:
            self.state = EVALUATING
        else:
            self.state = MONITORING
        return self.state

    def update(self, p, valid, event_id, quality_ok=True, label="simulation"):
        """Feed one window. `p` in [0,1] or None; `valid` = model+provenance ok.
        Returns the raised alert dict or None. Maintains the explicit state machine
        MONITORING -> EVALUATING -> ALERT_ACTIVE -> ACKNOWLEDGED -> MONITORING, with
        UNAVAILABLE for missing/invalid evidence."""
        now = self._clock()
        if not valid or p is None:
            self.reset_stream()
            self.state = UNAVAILABLE
            return None
        self.p_bar = self.beta * float(p) + (1 - self.beta) * self.p_bar
        gate = valid and quality_ok and self.p_bar >= self.tau
        self.d = self.d + 1 if gate else 0
        if self.d < self.k:
            self._settle_state()
            return None
        if event_id in self._seen_events:
            self._settle_state()
            return None
        if (now - self._last_alert_t) < self.cooldown_s:
            self._settle_state()
            return None
        self._seq += 1
        alert = {
            "alert_id": f"alert-{self._seq:04d}",
            "event_id": event_id,
            "label": label,                     # 'simulation' in the demo
            "p_bar": round(self.p_bar, 4),
            "persistence": self.d,
            "raised_at": now,
            "acknowledged": False,
            "kind": "simulation-alert",
            "message": "Simulation alert: possible distress-related evidence "
                       "(demo scenario rule, not a clinical determination).",
        }
        self._seen_events.add(event_id)
        self._last_alert_t = now
        self._alerts.append(alert)
        self.state = ALERT_ACTIVE
        return alert

    def latest(self):
        return self._alerts[-1] if self._alerts else None

    def active(self):
        """Most recent unacknowledged alert, if any."""
        for a in reversed(self._alerts):
            if not a["acknowledged"]:
                return a
        return None

    def acknowledge(self, alert_id):
        for a in self._alerts:
            if a["alert_id"] == alert_id:
                a["acknowledged"] = True
                self.state = ACKNOWLEDGED if self.active() is None else ALERT_ACTIVE
                return True
        return False


if __name__ == "__main__":
    t = {"v": 0.0}
    eng = AlertEngine(tau=0.5, beta=1.0, persistence_k=3, cooldown_s=10.0,
                      clock=lambda: t["v"])
    assert eng.state == MONITORING
    # first qualifying window -> EVALUATING (building persistence)
    t["v"] += 1
    eng.update(0.9, True, "ev-1")
    assert eng.state == EVALUATING, eng.state
    # three qualifying windows of one event -> one alert; dedupe suppresses repeats
    a = None
    for _ in range(4):
        t["v"] += 1
        a = eng.update(0.9, valid=True, event_id="ev-1") or a
    assert a is not None and a["event_id"] == "ev-1"
    assert eng.active() is not None and eng.state == ALERT_ACTIVE
    # same event again -> no new alert (dedupe)
    t["v"] += 1
    assert eng.update(0.9, True, "ev-1") is None
    # acknowledge clears active -> ACKNOWLEDGED
    assert eng.acknowledge(a["alert_id"]) and eng.active() is None
    assert eng.state == ACKNOWLEDGED, eng.state
    # invalid evidence -> UNAVAILABLE
    eng.update(None, True, "ev-1")
    assert eng.state == UNAVAILABLE, eng.state
    # a new event within cooldown is suppressed; after cooldown it can raise
    for _ in range(3):
        t["v"] += 1
        assert eng.update(0.9, True, "ev-2") is None        # cooldown
    t["v"] += 20
    a2 = None
    for _ in range(3):
        t["v"] += 1
        a2 = eng.update(0.9, True, "ev-3") or a2
    assert a2 is not None and a2["event_id"] == "ev-3"
    # invalid/low score resets persistence (no alert)
    eng2 = AlertEngine(beta=1.0, persistence_k=3, clock=lambda: t["v"])
    assert eng2.update(0.9, True, "x") is None
    assert eng2.update(None, True, "x") is None             # invalid resets
    assert eng2.d == 0
    print("PASS alerts  persistence+dedupe+cooldown+ack ok")

"""Causal blink vs sustained eye-closure discriminator.

Phase 1 (dev/three-modality). The Studio "Eye closure" proxy is the mean of the
MediaPipe eyeBlink blendshapes in [0,1]; a single value cannot tell a brief
blink (AU45-like) from a held eye closure (AU43-like). This module adds the
missing temporal distinction with a small causal state machine over timestamped
closure scores, so the live view can label the two differently.

Important: this is derived from blendshapes, which are NOT calibrated FACS. A
"sustained_closure" state is an AU43-*like* observation, not a measured AU43,
and must never be presented as a validated action unit. Pure numpy; no torch.
"""
from collections import namedtuple

EyeResult = namedtuple("EyeResult", "state duration event available")

OPEN = "open"
CLOSING = "closing"
SUSTAINED = "sustained_closure"
UNAVAILABLE = "unavailable"


class EyeClosureState:
    """Hysteresis state machine over eye-closure scores in [0,1].

    push(score, t) -> EyeResult. `score` near 1 means eyes closed. A closure
    shorter than `blink_max` seconds that then reopens emits event="blink";
    a closure held at least `sustained_min` seconds reports state=SUSTAINED.
    Missing/NaN scores or a time gap over `reset_gap` reset the machine so stale
    history never leaks into a new observation.
    """

    def __init__(self, close_on=0.50, open_below=0.35, blink_max=0.40,
                 sustained_min=0.60, reset_gap=0.50):
        if not 0 < open_below < close_on <= 1:
            raise ValueError("require 0 < open_below < close_on <= 1")
        self.close_on = close_on
        self.open_below = open_below
        self.blink_max = blink_max
        self.sustained_min = sustained_min
        self.reset_gap = reset_gap
        self.reset()

    def reset(self):
        self._closed = False
        self._closed_since = None
        self._last_t = None

    def push(self, score, t):
        # Validity + gap handling: unavailable output, never an invented state.
        if score is None or not (score == score) or not (0.0 <= float(score) <= 1.0):
            self.reset()
            return EyeResult(UNAVAILABLE, 0.0, None, False)
        if self._last_t is not None and (t - self._last_t > self.reset_gap or t <= self._last_t):
            self.reset()
        self._last_t = t
        score = float(score)

        event = None
        if not self._closed and score >= self.close_on:
            self._closed = True
            self._closed_since = t
        elif self._closed and score < self.open_below:
            duration = t - self._closed_since
            self._closed = False
            self._closed_since = None
            if duration <= self.blink_max:
                event = "blink"

        if self._closed:
            duration = t - self._closed_since
            state = SUSTAINED if duration >= self.sustained_min else CLOSING
        else:
            duration = 0.0
            state = OPEN
        return EyeResult(state, duration, event, True)


_LABEL = {OPEN: "Open", CLOSING: "Closing", SUSTAINED: "Sustained closure",
          UNAVAILABLE: "Unavailable"}


def label(result):
    """Short display label; shows 'Blink' on the step a blink completes."""
    if result.event == "blink":
        return "Blink"
    return _LABEL.get(result.state, "Unavailable")


if __name__ == "__main__":
    e = EyeClosureState()
    # Open eyes.
    assert e.push(0.1, 0.0).state == OPEN
    # Quick blink: close then reopen within blink_max.
    assert e.push(0.9, 0.10).state == CLOSING
    r = e.push(0.1, 0.30)  # 0.20s closure -> blink on reopen
    assert r.state == OPEN and r.event == "blink", r
    # Sustained closure: hold closed past sustained_min with in-stream samples
    # (gaps must stay under reset_gap, so step at ~0.2-0.4s like a real stream).
    e.push(0.9, 0.50)
    e.push(0.9, 0.90)
    assert e.push(0.9, 1.10).state == SUSTAINED  # 0.60s held
    r2 = e.push(0.05, 1.30)  # 0.80s total closure -> NOT a blink
    assert r2.state == OPEN and r2.event is None, r2
    # Gap reset and invalid input.
    assert e.push(0.9, 5.0).state == CLOSING  # gap > reset_gap restarts clock
    assert e.push(float("nan"), 5.1).state == UNAVAILABLE
    print("PASS eyestate")

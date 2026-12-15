"""Body live preview: abdominal motion, respiratory estimate, hand proximity.

One RGB camera, MediaPipe Tasks PoseLandmarker (same API family as the Face
mesh). Draws the abdominal ROI, a displacement/breathing graph, the measured
features and a clear 'HARM-Net: unavailable (untrained)' status -- never a
learned pain score. Use:
  python -P -B -m body.live               # webcam preview (needs pose_landmarker_full.task)
  python -P -B -m body.live --self-test   # headless no-person abstention check
Observations are behavioral, not a pain diagnosis.
"""
import argparse
import time
from collections import deque
from pathlib import Path
import numpy as np

from body.roi import abdominal_roi, normalize_point
from body.flow import FarnebackFlow, reference_subtract, signed_expansion, SignedMotion
from body.respiratory import estimate, RespiratoryEstimate
from body.proximity import ProximityTracker
from body.record import observation, feature_row
from body.harmnet import HARMNetInference

WRISTS = (15, 16)
RESP_WINDOW_S = 28.0
TASK_CANDIDATES = ("checkpoints/pose_landmarker_full.task",
                   "model_weights/pose_landmarker_full.task",
                   "pose_landmarker_full.task")


def _find_task(task_path=None):
    for c in ([task_path] if task_path else []) + list(TASK_CANDIDATES):
        if c and Path(c).is_file():
            return c
    raise FileNotFoundError(
        "pose_landmarker_full.task not found. Pass --task or place it in checkpoints/. "
        "It ships with the existing SilentVoice_ML/models and silentvoice_motion/models.")


def _torso_quality(lm):
    return float(np.clip(np.mean([lm[i, 3] for i in (11, 12, 23, 24)]), 0, 1))


class BodyPipeline:
    """Camera-independent core. `step(frame_bgr, gray, t)` returns a data-contract
    record. `pose_fn` (frame_bgr -> [33,4] array or None) is injectable for tests."""

    def __init__(self, checkpoint=None, task_path=None, pose_fn=None):
        self.flow = FarnebackFlow()
        self.motion = SignedMotion()
        self.prox = ProximityTracker()
        self.harm = HARMNetInference(checkpoint)
        self.buf = deque()
        self.graph = deque(maxlen=240)
        self.feat_window = deque(maxlen=20)
        self._pose_fn = pose_fn
        self._task_path = task_path
        self._landmarker = None

    def _build_landmarker(self):
        import mediapipe as mp
        v = mp.tasks.vision
        opts = v.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=_find_task(self._task_path)),
            running_mode=v.RunningMode.IMAGE, num_poses=1)
        self._landmarker = v.PoseLandmarker.create_from_options(opts)
        self._mp = mp
        return self._landmarker

    def _detect(self, frame_bgr):
        if self._pose_fn is not None:
            return self._pose_fn(frame_bgr)
        lmk = self._landmarker or self._build_landmarker()
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                             data=np.ascontiguousarray(frame_bgr[:, :, ::-1]))
        res = lmk.detect(img)
        if not res.pose_landmarks:
            return None
        return np.array([[p.x, p.y, p.z, p.visibility] for p in res.pose_landmarks[0]], float)

    def _trim(self, t):
        while self.buf and t - self.buf[0][0] > RESP_WINDOW_S:
            self.buf.popleft()

    def _unavailable(self, t, Q):
        self.flow.reset(); self.motion.reset(); self.prox.reset(); self.buf.clear(); self.feat_window.clear()
        return self._emit(t, None, 0.0, 0.0, Q,
                          {"D": 0., "V": 0., "A": 0., "status": "reset"},
                          {"status": "unavailable", "proximity": None},
                          RespiratoryEstimate("unavailable", "no abdominal signal"))

    def step(self, frame_bgr, gray, t):
        h, w = gray.shape[:2]
        lm = self._detect(frame_bgr)
        if lm is None or lm.shape[0] < 33:
            return self._unavailable(t, 0.0)
        box, geo = abdominal_roi(lm, w, h)
        Q = _torso_quality(lm)
        if box is None:
            return self._unavailable(t, Q)
        flow = self.flow(gray)
        E = M = 0.0
        if flow is not None:
            sh_y = int(np.clip(geo["shoulder"][1], 0, h - 1))
            ref = np.zeros((h, w), bool); ref[max(sh_y - 8, 0):sh_y + 8, :] = True
            v_rel = reference_subtract(flow, ref)
            roi = np.zeros((h, w), bool); roi[box[1]:box[3], box[0]:box[2]] = True
            E, M = signed_expansion(v_rel, roi)
        motion = self.motion.update(E, t)
        self.buf.append((t, motion["D"])); self._trim(t)
        resp = estimate([b[0] for b in self.buf], [b[1] for b in self.buf])
        wr = [normalize_point(lm[i, :2] * [w, h], geo) for i in WRISTS if lm[i, 3] >= 0.55]
        prox = self.prox.update(wr, geo.get("abdomen_norm"), t)
        row = feature_row(resp, motion, prox, E, M, Q)
        self.feat_window.append(row)
        harm = None
        if self.harm.available and len(self.feat_window) == self.feat_window.maxlen:
            win = np.asarray(self.feat_window, np.float32)
            harm = self.harm.predict(win, q=win[:, 9])
        self.graph.append(motion["D"])
        return self._emit(t, box, E, M, Q, motion, prox, resp, harm)

    def _emit(self, t, box, E, M, Q, motion, prox, resp, harm=None):
        rec = observation(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          RESP_WINDOW_S * 1000, resp, motion, prox, E, M, Q,
                          harmnet_result=harm)
        rec["_box"] = box
        return rec


def _draw(frame, rec, cv2, fps, ms):
    box = rec.get("_box")
    if box:
        cv2.rectangle(frame, box[:2], box[2:], (120, 220, 160), 2)
    f = rec["features"] or {}
    bpm = f.get("breaths_per_min")
    pred = rec.get("prediction")
    harm_txt = "HARM-Net: unavailable (untrained)" if not pred else f"HARM-Net (synthetic): {pred['value']:.2f}"
    lines = ["BODY PREVIEW (research) | Q to quit",
             f"status {rec['status']} | quality {rec['quality']:.2f} | {fps:.1f} FPS {ms:.0f} ms",
             f"breaths/min {bpm if bpm is not None else '--'} | expansion E {f.get('signed_expansion_E','--')}",
             f"hand-abdomen G {f.get('hand_abdomen_proximity_G','--')} | {harm_txt}"]
    for i, s in enumerate(lines):
        cv2.putText(frame, s, (8, 24 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 255, 255), 2)
    return frame


def self_test():
    """No camera / no model asset: inject a no-person detector -> graceful record."""
    pipe = BodyPipeline(pose_fn=lambda frame: None)
    frame = np.zeros((240, 320, 3), np.uint8)
    gray = np.zeros((240, 320), np.uint8)
    rec = pipe.step(frame, gray, time.monotonic())
    assert rec["modality"] == "body" and rec["status"] == "unavailable"
    assert rec["prediction"] is None
    print("PASS body.live self-test: no-person abstention, prediction=None")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--checkpoint")
    p.add_argument("--task")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    import cv2
    pipe = BodyPipeline(args.checkpoint, task_path=args.task)
    cam = cv2.VideoCapture(args.device)
    if not cam.isOpened():
        raise RuntimeError("camera unavailable")
    fps, tick = 0.0, None
    try:
        while True:
            start = time.monotonic()
            ok, frame = cam.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rec = pipe.step(frame, gray, start)
            if tick is not None:
                fps = .85 * fps + .15 / max(start - tick, 1e-3) if fps else 1 / max(start - tick, 1e-3)
            tick = start
            frame = _draw(frame, rec, cv2, fps, 1000 * (time.monotonic() - start))
            if len(pipe.graph) > 1:
                h, w = frame.shape[:2]
                g = np.array(pipe.graph)
                g = (g - g.min()) / (g.ptp() + 1e-6)
                xs = np.linspace(w - 6 * len(g), w - 1, len(g)).astype(int)
                ys = (h - 12 - 60 * g).astype(int)
                for i in range(1, len(g)):
                    cv2.line(frame, (xs[i - 1], ys[i - 1]), (xs[i], ys[i]), (120, 220, 160), 2)
            cv2.imshow("SilentVoice Body", frame)
            if cv2.waitKey(1) & 255 in (27, 113):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

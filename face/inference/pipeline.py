"""FacePipeline: per-frame facial evidence record from the SHARED camera.

Repairs the integrated-provider defect where the camera fed only the body model.
`step(frame_bgr, t)` returns a data-contract face record (modality='face') with a
measured quality, a documented fixed-dim fusion vector (face geometry + ResNet-18
embedding summary + temporal activity) and status available/unavailable. It mirrors
BodyPipeline and takes an injectable `assess_fn` for headless tests, so it needs no
camera or checkpoints to be verified.

No learned pain score is emitted here (that needs a reviewed PSPI head and personal
calibration via face.studio); this pipeline supplies the facial OBSERVATION stream
that fusion was previously missing. Missing facial evidence is 'unavailable', never
'no pain'. The 0-16 PSPI contract and eye-state proxy remain in face.pspi_contract
and face.studio and are unchanged.
"""
import time
from pathlib import Path
import numpy as np

FACE_FUSION_DIM = 8          # matches multimodal DEFAULT_DIMS_4["face"]
SCHEMA_VERSION = "1.0"


def face_record(status, quality=None, fusion_vector=None, embedding_norm=None,
                source="live", provenance="one shared camera (face+abdomen)",
                error=None, window_ms=None, timestamp_utc=None):
    return {
        "schema_version": SCHEMA_VERSION,
        "modality": "face",
        "timestamp_utc": timestamp_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "window_ms": window_ms,
        "source": source,
        "provenance": provenance,
        "model_version": "arpt-embedding-stream-v1",
        "status": status,
        "features": (None if fusion_vector is None else
                     {"fusion_vector": [round(float(v), 5) for v in fusion_vector],
                      "embedding_norm": embedding_norm}),
        "prediction": None,          # no learned pain score in the live stream
        "quality": quality,
        "uncertainty": None,
        "error": error,
    }


class FacePipeline:
    """`assess_fn(frame_bgr) -> (status, quality, embedding[512] or None)` is
    injectable for tests. Without it, tries the YuNet detector + ResNet-18 encoder
    (checkpoints/ relative to cwd); if unavailable, every step abstains."""

    def __init__(self, assess_fn=None, model_dir=None):
        self._assess_fn = assess_fn
        self.available = assess_fn is not None
        self._det = None
        self._net = None
        self._prev = None            # previous unit embedding (temporal activity)
        self._crop = None
        self._feature = None
        if assess_fn is None:
            try:                      # best-effort; stays unavailable if missing
                from face.inference.camera import detector, encoder, crop, feature
                if model_dir:
                    import os
                    os.chdir(model_dir)        # pragma: no cover
                self._det = detector()
                self._net = encoder()
                self._crop, self._feature = crop, feature
                self.available = True
            except Exception:
                self.available = False

    def _measure(self, frame_bgr):
        """Return (status, quality, embedding[512] or None)."""
        if self._assess_fn is not None:
            return self._assess_fn(frame_bgr)
        if not self.available:
            return "model unavailable", 0.0, None
        patch, status, q = self._crop(frame_bgr, self._det)
        if patch is None:
            return status, float(q), None
        emb = self._feature(self._net, patch)[0].detach().cpu().numpy()
        return "ready", float(q), emb

    def step(self, frame_bgr, t=None):
        status, q, emb = self._measure(frame_bgr)
        if emb is None:
            self._prev = None
            return face_record("unavailable" if status != "ready" else "unavailable",
                               quality=float(q), error=None)
        emb = np.asarray(emb, dtype=np.float64)
        norm = float(np.linalg.norm(emb))
        if not np.isfinite(norm) or norm < 1e-6:
            self._prev = None
            return face_record("unavailable", quality=float(q))
        unit = emb / norm
        activity = 0.0
        if self._prev is not None:
            activity = float(np.clip(1.0 - float(unit @ self._prev), 0.0, 1.0))
        self._prev = unit
        h, w = frame_bgr.shape[:2]
        box = self._last_box()
        vec = self._fusion_vector(q, box, w, h, unit, activity)
        return face_record("available", quality=float(q), fusion_vector=vec,
                           embedding_norm=round(norm, 4))

    def _last_box(self):
        if self._det is not None and getattr(self._det, "faces", None) is not None:
            try:
                return [float(v) for v in self._det.faces[0][:4]]
            except Exception:
                return None
        return None

    @staticmethod
    def _fusion_vector(q, box, w, h, unit, activity):
        """Documented 8-d: [quality, box_cx, box_cy, box_scale, aspect,
        emb_mean, emb_std, temporal_activity]. All measured; no pain score."""
        if box is not None:
            x, y, bw, bh = box
            cx, cy = (x + bw / 2) / max(w, 1), (y + bh / 2) / max(h, 1)
            scale, aspect = bw / max(w, 1), (bh / bw if bw else 0.0)
        else:
            cx = cy = scale = aspect = 0.0
        return [float(q), cx, cy, scale, aspect,
                float(unit.mean()), float(unit.std()), activity]


def self_test():
    """Inject a no-face assessor and a fake-embedding assessor; verify both paths."""
    none_pipe = FacePipeline(assess_fn=lambda f: ("no face", 0.0, None))
    r0 = none_pipe.step(np.zeros((120, 160, 3), np.uint8))
    assert r0["modality"] == "face" and r0["status"] == "unavailable" and r0["prediction"] is None

    rng = np.random.default_rng(0)
    emb = rng.standard_normal(512)
    ok_pipe = FacePipeline(assess_fn=lambda f: ("ready", 0.8, emb))
    r1 = ok_pipe.step(np.zeros((480, 640, 3), np.uint8))
    assert r1["status"] == "available"
    assert len(r1["features"]["fusion_vector"]) == FACE_FUSION_DIM
    assert r1["quality"] == 0.8 and r1["prediction"] is None
    print("PASS face.pipeline  shared-camera face stream (unavailable + available paths)")


if __name__ == "__main__":
    self_test()

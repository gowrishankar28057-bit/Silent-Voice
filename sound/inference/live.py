"""Sound live preview: Log-Mel spectrogram, acoustic descriptors, event status.

One microphone (16 kHz mono via sounddevice). Shows a rolling spectrogram, the
measured descriptors, source/quality status, latency and a clear
'RAST-Net: unavailable (untrained)' line -- never a learned pain/event score
without a reviewed checkpoint. Use:
  python -P -B -m sound.live               # microphone preview
  python -P -B -m sound.live --self-test   # headless, synthetic audio, no mic
Observed acoustic events are behavioral, not a pain diagnosis.
"""
import argparse
import time
import numpy as np

from sound.features import FS, WIN_S, HOP_S, log_mel, frame_quality, descriptors
from sound.rastnet import RASTNetInference
from sound.record import observation


class SoundPipeline:
    """Rolling 2 s @16 kHz buffer. push(chunk) -> (record, logmel, quality)."""

    def __init__(self, checkpoint=None):
        self.buf = np.zeros(int(FS * WIN_S), np.float32)
        self.rast = RASTNetInference(checkpoint)

    def push(self, chunk):
        chunk = np.asarray(chunk, np.float32).reshape(-1)
        n = min(chunk.size, self.buf.size)
        if n:
            self.buf = np.roll(self.buf, -n)
            self.buf[-n:] = chunk[-n:]
        return self.analyze()

    def analyze(self):
        lm = log_mel(self.buf)
        q = frame_quality(self.buf)
        d = descriptors(self.buf)
        rast = self.rast.predict(lm, q)
        rec = observation(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          int(WIN_S * 1000), d, float(q.mean()), rast)
        return rec, lm, q


def _spectrogram_image(lm):
    import cv2
    img = lm.T[::-1]                      # [mels, frames], low freq at bottom
    img = (img - img.min()) / (img.ptp() + 1e-6)
    img = (img * 255).astype(np.uint8)
    img = cv2.applyColorMap(cv2.resize(img, (640, 256)), cv2.COLORMAP_MAGMA)
    return img


def self_test():
    pipe = SoundPipeline()
    t = np.arange(0, HOP_S, 1.0 / FS)
    tone = 0.3 * np.sin(2 * np.pi * 200 * t).astype(np.float32)
    rec = lm = None
    for _ in range(4):
        rec, lm, q = pipe.push(tone)
    assert rec["modality"] == "sound" and rec["status"] == "available"
    assert rec["prediction"] is None           # untrained RAST-Net
    assert lm.shape[1] == 64
    print("PASS sound.live self-test: features available, RAST-Net prediction=None")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint")
    p.add_argument("--seconds", type=float, default=0.0, help="0 = run until Ctrl-C")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    import sounddevice as sd
    import cv2
    pipe = SoundPipeline(args.checkpoint)
    hop = int(FS * HOP_S)
    start = time.monotonic()
    try:
        while args.seconds <= 0 or time.monotonic() - start < args.seconds:
            t0 = time.monotonic()
            chunk = sd.rec(hop, samplerate=FS, channels=1, dtype="float32")
            sd.wait()
            rec, lm, q = pipe.push(chunk[:, 0])
            ms = 1000 * (time.monotonic() - t0 - HOP_S)
            img = _spectrogram_image(lm)
            f = rec["features"]
            lines = ["SOUND PREVIEW (research) | close window / Ctrl-C to quit",
                     f"RMS {f['rms']:.3f} | centroid {f['spectral_centroid_hz']:.0f} Hz | "
                     f"F0 {f['f0_hz'] if f['f0_hz'] else '--'} | quality {rec['quality']:.2f} | proc {ms:.0f} ms",
                     f"attribution {rec['attribution']} | RAST-Net: unavailable (untrained)"]
            for i, s in enumerate(lines):
                cv2.putText(img, s, (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1)
            cv2.imshow("SilentVoice Sound", img)
            if cv2.waitKey(1) & 255 in (27, 113):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

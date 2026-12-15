"""S1/S2/S3 - acquisition framing, Log-Mel spectrogram and acoustic descriptors.

Pure numpy (no librosa/scipy). Fs=16 kHz mono, 2 s rolling window. Custom
analysis frame N=400 (25 ms), hop H=160 (10 ms), 64 Mel bands. Descriptors:
RMS, spectral centroid, F0 (autocorrelation, voiced only), HNR, voiced duration
fraction and onset recurrence. Per-frame quality combines clipping and a noise
ratio. These are measured acoustic quantities, not pain or emotion labels.
"""
import numpy as np

FS = 16000
WIN_S = 2.0
HOP_S = 0.5
N_FFT = 400
HOP = 160
N_MELS = 64
FMIN, FMAX = 50.0, 7800.0


def _hz2mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel2hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(n_fft=N_FFT, n_mels=N_MELS, fs=FS, fmin=FMIN, fmax=FMAX):
    freqs = np.fft.rfftfreq(n_fft, 1.0 / fs)
    pts = _mel2hz(np.linspace(_hz2mel(fmin), _hz2mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, freqs.size))
    for i in range(1, n_mels + 1):
        lo, ce, hi = pts[i - 1], pts[i], pts[i + 1]
        left = (freqs - lo) / max(ce - lo, 1e-9)
        right = (hi - freqs) / max(hi - ce, 1e-9)
        fb[i - 1] = np.clip(np.minimum(left, right), 0, None)
    return fb


MEL_FB = mel_filterbank()


def frame_signal(x, n=N_FFT, h=HOP):
    x = np.asarray(x, float)
    if x.size < n:
        x = np.pad(x, (0, n - x.size))
    count = 1 + (x.size - n) // h
    idx = np.arange(n)[None, :] + h * np.arange(count)[:, None]
    return x[idx] * np.hanning(n)


def stft_mag(x, n=N_FFT, h=HOP):
    return np.abs(np.fft.rfft(frame_signal(x, n, h), axis=1))


def log_mel(x):
    power = stft_mag(x) ** 2
    mel = power @ MEL_FB.T
    return np.log(mel + 1e-6)


def frame_quality(x, n=N_FFT, h=HOP):
    fr = frame_signal(x, n, h)
    clip = (np.abs(fr) > 0.98).mean(axis=1)
    e = np.sqrt((fr ** 2).mean(axis=1))
    noise = np.percentile(e, 10) + 1e-6
    snr = np.clip(e / (noise * 4.0), 0, 1)
    return np.clip((1.0 - clip) * snr, 0, 1)


def descriptors(x):
    x = np.asarray(x, float)
    rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    mag = stft_mag(x)
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / FS)
    spec = mag.mean(axis=0)
    centroid = float((freqs * spec).sum() / (spec.sum() + 1e-9))
    xc = x - x.mean()
    ac = np.correlate(xc, xc, "full")[xc.size - 1:]
    lo, hi = int(FS / 400), int(FS / 50)
    f0, hnr = 0.0, 0.0
    if hi < ac.size and ac[0] > 0:
        k = int(np.argmax(ac[lo:hi])) + lo
        r = ac[k] / ac[0]
        if r > 0.3:
            f0 = FS / k
            hnr = 10.0 * np.log10(max(r, 1e-6) / max(1 - r, 1e-6))
    fr = frame_signal(x)
    e = np.sqrt((fr ** 2).mean(axis=1))
    thr = e.mean() + 0.5 * e.std() if e.size else 0.0
    voiced = e > thr
    duration = float(voiced.mean()) if voiced.size else 0.0
    recurrence = int(np.sum((~voiced[:-1]) & voiced[1:])) if voiced.size > 1 else 0
    return {"rms": rms, "centroid": centroid, "f0": f0, "hnr": float(hnr),
            "duration": duration, "recurrence": recurrence}


if __name__ == "__main__":
    t = np.arange(0, WIN_S, 1.0 / FS)
    tone = 0.5 * np.sin(2 * np.pi * 200 * t)
    lm = log_mel(tone)
    assert lm.shape[1] == N_MELS and lm.shape[0] > 50, lm.shape
    d = descriptors(tone)
    assert abs(d["f0"] - 200) < 10, d["f0"]
    q = frame_quality(tone)
    assert q.shape[0] == lm.shape[0] and (q >= 0).all() and (q <= 1).all()
    silent = descriptors(np.zeros_like(tone))
    assert silent["f0"] == 0.0 and silent["rms"] == 0.0
    print("PASS sound.features  logmel=%s  f0=%.1f centroid=%.0f" % (lm.shape, d["f0"], d["centroid"]))

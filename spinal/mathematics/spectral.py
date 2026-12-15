"""S5 one-sided PSD and band power (NumPy). AUXILIARY evidence only in v1.

  PSD_i[k] = c_k * |FFT(w . Z_i)[k]|^2 / (f_s * sum_t w_t^2)
with c_k = 2 for interior positive bins and 1 for DC / Nyquist. Band power
E_ib ~= sum_k PSD_i[k] * df over a VERIFIED band. For 500 samples at 1 kHz the
native bin spacing df is 2 Hz. Units are µV^2/Hz before z-scoring. Frequency is
NOT a pain location or severity; the 30-150 Hz reference band is a published
laser-response comparison band, not a universal 'pain band'.
"""
import numpy as np


def one_sided_psd(z, fs, window="hann"):
    """z: [C, T] (one window). Returns (freqs[F], psd[C, F]) with Parseval-correct
    one-sided scaling (c_k = 2 interior, 1 at DC/Nyquist)."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 1:
        z = z[None]
    c, t = z.shape
    if window == "hann":
        w = np.hanning(t)
    elif window in (None, "rect", "boxcar"):
        w = np.ones(t)
    else:
        raise ValueError(f"unknown window {window}")
    wsum2 = np.sum(w ** 2)
    spec = np.fft.rfft(z * w[None], axis=1)
    psd = (np.abs(spec) ** 2) / (fs * wsum2)
    ck = np.full(psd.shape[1], 2.0)
    ck[0] = 1.0
    if t % 2 == 0:                       # Nyquist bin present
        ck[-1] = 1.0
    psd = psd * ck[None]
    freqs = np.fft.rfftfreq(t, d=1.0 / fs)
    return freqs, psd


def band_power(freqs, psd, lo, hi):
    """E_ib ~= sum PSD * df over [lo, hi]. Returns [C]."""
    freqs = np.asarray(freqs, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)
    if psd.ndim == 1:
        psd = psd[None]
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    mask = (freqs >= lo) & (freqs <= hi)
    return psd[:, mask].sum(axis=1) * df


def band_feature_matrix(z, fs, bands):
    """Convenience: per-channel band powers for a list of (lo, hi) bands.
    Returns [C, len(bands)] -- a classical-baseline feature block."""
    freqs, psd = one_sided_psd(z, fs)
    return np.stack([band_power(freqs, psd, lo, hi) for lo, hi in bands], axis=1)


if __name__ == "__main__":
    fs = 1000.0
    t = np.arange(500) / fs              # 500 samples @ 1 kHz -> df = 2 Hz
    freqs, _ = one_sided_psd(np.zeros((1, 500)), fs)
    df = freqs[1] - freqs[0]
    assert abs(df - 2.0) < 1e-9, df
    # A pure tone concentrates power at its bin; Parseval within a few %.
    f0 = 60.0
    x = np.sin(2 * np.pi * f0 * t)[None]
    freqs, psd = one_sided_psd(x, fs, window="rect")
    total = band_power(freqs, psd, 0, fs / 2)[0]
    assert abs(total - np.mean(x ** 2)) / np.mean(x ** 2) < 0.05, total
    peak = freqs[np.argmax(psd[0])]
    assert abs(peak - f0) <= df, peak
    bands = band_feature_matrix(np.repeat(x, 3, 0), fs, [(30, 150), (0, 30)])
    assert bands.shape == (3, 2) and bands[0, 0] > bands[0, 1]
    print("PASS spinal.spectral  df=%.1f Hz  peak=%.1f Hz" % (df, peak))

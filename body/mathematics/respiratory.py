"""B4 - respiratory separation from a signed motion signal (pure numpy).

S(t) = B(t) + R(t) + N(t): B = breathing-band component, R = residual motion,
N = noise. We estimate B causally over a rolling window by band-limiting around
the dominant spectral peak inside a declared candidate band, and report the
dominant frequency F*, breaths/min (60*F*) ONLY when enough valid cycles and a
clear peak are present. Otherwise the estimate is 'unavailable' -- never an
invented breathing rate. R_hat = detrended S - B_hat includes other movement and
error, and is NOT a pain signal.
"""
import numpy as np

CANDIDATE_BAND_HZ = (0.1, 0.6)   # ~6-36 breaths/min
MIN_CYCLES = 3.0                 # window must span at least this many cycles at F*
MIN_PROMINENCE = 3.0             # peak PSD / median in-band PSD


class RespiratoryEstimate:
    __slots__ = ("status", "reason", "freq_hz", "bpm", "band", "residual",
                 "irregularity", "n_samples")

    def __init__(self, status, reason="", freq_hz=None, bpm=None, band=None,
                 residual=None, irregularity=None, n_samples=0):
        self.status = status
        self.reason = reason
        self.freq_hz = freq_hz
        self.bpm = bpm
        self.band = band              # last B_hat value
        self.residual = residual      # last R_hat value
        self.irregularity = irregularity
        self.n_samples = n_samples

    def as_dict(self):
        return {k: getattr(self, k) for k in self.__slots__}


def _resample_uniform(times, values):
    t = np.asarray(times, float)
    v = np.asarray(values, float)
    if t.size < 8 or not (np.all(np.isfinite(t)) and np.all(np.isfinite(v))):
        return None
    order = np.argsort(t)
    t, v = t[order], v[order]
    span = t[-1] - t[0]
    if span <= 0:
        return None
    dt = np.median(np.diff(t))
    if dt <= 0:
        return None
    n = int(round(span / dt)) + 1
    if n < 8:
        return None
    grid = np.linspace(t[0], t[-1], n)
    return grid, np.interp(grid, t, v), 1.0 / dt


def estimate(times, values, band=CANDIDATE_BAND_HZ, min_cycles=MIN_CYCLES,
             min_prominence=MIN_PROMINENCE):
    """Estimate breathing frequency/residual from timestamped signed motion."""
    r = _resample_uniform(times, values)
    if r is None:
        return RespiratoryEstimate("unavailable", "insufficient or invalid samples",
                                    n_samples=0 if times is None else len(times))
    grid, sig, fs = r
    n = sig.size
    sig = sig - sig.mean()
    span = grid[-1] - grid[0]

    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spec = np.fft.rfft(sig)
    psd = (spec.conjugate() * spec).real
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    if not in_band.any() or psd[in_band].sum() <= 0:
        return RespiratoryEstimate("unavailable", "no in-band energy", n_samples=n)

    band_psd = np.where(in_band, psd, 0.0)
    k = int(np.argmax(band_psd))
    f_star = float(freqs[k])
    if f_star <= 0:
        return RespiratoryEstimate("unavailable", "no positive peak", n_samples=n)
    if span * f_star < min_cycles:
        return RespiratoryEstimate("unavailable",
                                   f"too few cycles ({span * f_star:.1f} < {min_cycles})",
                                   n_samples=n)
    med = np.median(psd[in_band][psd[in_band] > 0]) if np.any(psd[in_band] > 0) else 0.0
    if med <= 0 or psd[k] / med < min_prominence:
        return RespiratoryEstimate("unavailable", "peak not prominent", n_samples=n)

    # Band-limited reconstruction B_hat: keep bins within +/-25% of F*.
    keep = np.abs(freqs - f_star) <= 0.25 * f_star
    band_spec = np.where(keep, spec, 0.0)
    b_hat = np.fft.irfft(band_spec, n=n)
    r_hat = sig - b_hat

    # Irregularity I = SD of intervals between B_hat zero-up-crossings.
    s = np.sign(b_hat)
    ups = np.where((s[:-1] <= 0) & (s[1:] > 0))[0]
    irregularity = None
    if ups.size >= 3:
        intervals = np.diff(grid[ups])
        irregularity = float(np.std(intervals))

    return RespiratoryEstimate("available", "", freq_hz=f_star, bpm=60.0 * f_star,
                               band=float(b_hat[-1]), residual=float(r_hat[-1]),
                               irregularity=irregularity, n_samples=n)


if __name__ == "__main__":
    fs, f0, dur = 10.0, 0.25, 24.0
    t = np.arange(0, dur, 1 / fs)
    s = np.sin(2 * np.pi * f0 * t) + 0.05 * np.random.default_rng(0).standard_normal(t.size)
    e = estimate(t, s)
    assert e.status == "available", e.reason
    assert abs(e.freq_hz - f0) < 0.03 and abs(e.bpm - 15.0) < 2.0, (e.freq_hz, e.bpm)
    flat = estimate(t, np.zeros_like(t))
    assert flat.status == "unavailable"
    short = estimate(t[:5], s[:5])
    assert short.status == "unavailable"
    print("PASS respiratory  F*=%.3f Hz  bpm=%.1f" % (e.freq_hz, e.bpm))

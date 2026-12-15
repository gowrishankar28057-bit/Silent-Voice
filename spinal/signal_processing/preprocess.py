"""S2-S4 deterministic front end for spinal-region signals (NumPy only).

Implements the measured/engineering stages of NSTF_FORMULAS.md:

  S2 Amplifier + ADC   v = G x + o ; counts = clip(round(v/Delta)) ;
                       x_hat = (counts*Delta - o)/G    (Delta = 2*V_FS/2^N)
                       Already-calibrated microvolts BYPASS this stage.
  S3 Artifact project  P = I - U_k U_k^T ; X_clean = P X   (U_k orthonormal)
                       + anti-alias then decimate 10 kHz -> 1 kHz (brickwall FFT).
  S4 Standardize       Z = (X_clean - mu)/(sigma + eps)   (mu,sigma fit on TRAIN
                       folds only; stored in checkpoint, never fit on test labels).

Plus a quality gate on channel coverage / finiteness / clipping / artifact
indicators / timestamp integrity -- an INPUT-quality measure, not confidence in
pain. No stage invents physiology; every transform is reversible or documented.
"""
import numpy as np

EPS = 1e-6


# ---------------------------------------------------------------- S2 ADC -----
def adc_encode(volts, n_bits=24, v_fs=1.0):
    """Forward ADC (used by the virtual hardware / simulator).

    Returns (counts int array, saturated bool mask). Δ = 2*V_FS / 2^N.
    """
    volts = np.asarray(volts, dtype=np.float64)
    levels = 2 ** n_bits
    delta = 2.0 * v_fs / levels
    lo, hi = -(2 ** (n_bits - 1)), 2 ** (n_bits - 1) - 1
    raw = np.round(volts / delta)
    counts = np.clip(raw, lo, hi).astype(np.int64)
    saturated = raw != counts
    return counts, saturated


def adc_reconstruct(counts, n_bits=24, v_fs=1.0, gain=1.0, offset=0.0,
                    to_microvolts=True):
    """S2 inverse: counts -> physical units. x_hat = (counts*Δ - o)/G.

    `gain` is in volts per physical-unit; `to_microvolts` converts V->µV ONCE.
    """
    counts = np.asarray(counts, dtype=np.float64)
    delta = 2.0 * v_fs / (2 ** n_bits)
    x_hat = (counts * delta - offset) / gain
    if to_microvolts:
        x_hat = x_hat * 1e6
    return x_hat


def quantization_delta(n_bits=24, v_fs=1.0):
    return 2.0 * v_fs / (2 ** n_bits)


# ---------------------------------------------------- S3 artifact / SSP -------
def ssp_projector(u_k):
    """P = I - U_k U_k^T for an orthonormal column basis U_k ([C, k])."""
    u = np.asarray(u_k, dtype=np.float64)
    if u.ndim != 2:
        raise ValueError("U_k must be [channels, k]")
    c = u.shape[0]
    return np.eye(c) - u @ u.T


def apply_ssp(x, projector):
    """X_clean = P X. X is [C, T]; projector is [C, C]."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] != projector.shape[0]:
        raise ValueError("channel mismatch between X and projector")
    return projector @ x


def ecg_regress(x, ecg, basis=None):
    """Optional X_clean = X - B E. `ecg` is [r, T] reference(s); B is least-squares
    fit on the provided (training/reference) segment only."""
    x = np.asarray(x, dtype=np.float64)
    e = np.atleast_2d(np.asarray(ecg, dtype=np.float64))
    b = basis if basis is not None else x @ e.T @ np.linalg.pinv(e @ e.T)
    return x - b @ e, b


def antialias_decimate(x, factor):
    """Brickwall (FFT) anti-alias to the new Nyquist, then stride by `factor`.

    X is [C, T]; returns [C, T//factor]. Deterministic and testable: content
    above the decimated Nyquist is removed before downsampling (no aliasing).
    """
    x = np.asarray(x, dtype=np.float64)
    if factor < 1 or int(factor) != factor:
        raise ValueError("factor must be a positive integer")
    factor = int(factor)
    if factor == 1:
        return x.copy()
    c, t = x.shape
    spec = np.fft.rfft(x, axis=1)
    cutoff = (t // factor) // 2          # bins to keep (new Nyquist)
    spec[:, cutoff + 1:] = 0.0
    filtered = np.fft.irfft(spec, n=t, axis=1)
    return filtered[:, ::factor]


# --------------------------------------------------- S4 standardization -------
def fit_standardizer(x_train):
    """Return (mu, sigma) per channel from TRAINING data only. X is [C, T] or
    [N, C, T]."""
    x = np.asarray(x_train, dtype=np.float64)
    axis = (0, 2) if x.ndim == 3 else 1
    mu = x.mean(axis=axis)
    sigma = x.std(axis=axis)
    return mu, sigma


def standardize(x, mu, sigma, eps=EPS):
    """Z = (X - mu)/(sigma + eps). mu/sigma come from the checkpoint (train fit)."""
    x = np.asarray(x, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64).reshape(-1, 1)
    sigma = np.asarray(sigma, dtype=np.float64).reshape(-1, 1)
    return (x - mu) / (sigma + eps)


# --------------------------------------------------------- quality gate -------
def quality_gate(x, expected_channels, clip_mask=None, timestamp_ok=True,
                 artifact_ratio=0.0, min_coverage=0.9, max_clip=0.02,
                 max_artifact=0.5):
    """INPUT-quality gate (not pain confidence). Returns a dict with a boolean
    `ok` and the measured sub-scores so callers can abstain honestly."""
    x = np.asarray(x, dtype=np.float64)
    present = x.shape[0]
    coverage = present / expected_channels if expected_channels else 0.0
    finite = bool(np.isfinite(x).all())
    clip_frac = float(np.mean(clip_mask)) if clip_mask is not None else 0.0
    quality = 0.0
    if finite and timestamp_ok:
        quality = max(0.0, min(1.0, coverage)) * (1.0 - clip_frac) * (1.0 - artifact_ratio)
    ok = bool(finite and timestamp_ok and coverage >= min_coverage
              and clip_frac <= max_clip and artifact_ratio <= max_artifact)
    return {"ok": ok, "coverage": round(coverage, 4), "finite": finite,
            "clip_fraction": round(clip_frac, 4), "artifact_ratio": round(artifact_ratio, 4),
            "timestamp_ok": bool(timestamp_ok), "quality": round(float(quality), 4)}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # S2: ideal quantization error <= Delta/2 away from saturation; V->uV once.
    v = rng.uniform(-0.4, 0.4, size=(4, 256))
    counts, sat = adc_encode(v, n_bits=24, v_fs=1.0)
    rec_v = adc_reconstruct(counts, n_bits=24, v_fs=1.0, gain=1.0, to_microvolts=False)
    assert np.max(np.abs(rec_v - v)) <= quantization_delta(24, 1.0) / 2 + 1e-12
    assert not sat.any()
    sat_counts, sat_mask = adc_encode(np.array([[10.0]]), n_bits=16, v_fs=1.0)
    assert sat_mask.all()                                   # clipped & flagged
    # S3 SSP: P idempotent, symmetric, removes the basis direction.
    u = np.linalg.qr(rng.standard_normal((6, 2)))[0]
    P = ssp_projector(u)
    assert np.allclose(P @ P, P) and np.allclose(P, P.T)
    assert np.allclose(apply_ssp(u[:, [0]].repeat(8, 1), P), 0.0, atol=1e-9)
    # S3 decimate: a tone above the new Nyquist is rejected (no aliasing).
    t = np.arange(1000)
    hi = np.sin(2 * np.pi * 0.45 * t)[None]                 # 450 Hz at fs=1000
    dec = antialias_decimate(np.repeat(hi, 2, 0), factor=4)  # new Nyquist 125 Hz
    assert np.sqrt(np.mean(dec ** 2)) < 0.1, "alias leaked"
    # S4: standardize with train-fit mu/sigma -> ~0 mean / ~1 std.
    xtr = rng.standard_normal((3, 500)) * 5 + 2
    mu, sg = fit_standardizer(xtr)
    z = standardize(xtr, mu, sg)
    assert abs(z.mean()) < 1e-6 and abs(z.std() - 1.0) < 1e-2
    # quality gate
    g = quality_gate(xtr, expected_channels=3)
    assert g["ok"] and 0.0 <= g["quality"] <= 1.0
    bad = quality_gate(xtr[:1], expected_channels=3)         # 1/3 coverage
    assert not bad["ok"]
    print("PASS spinal.preprocess  delta=%.3e  ssp/decimate/standardize/gate ok"
          % quantization_delta(24, 1.0))

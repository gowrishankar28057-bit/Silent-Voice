"""Single source of truth for the Face PSPI output contract (0-16).

Rationale (dev/three-modality, Phase 1): the live Studio index is a sigmoid in
[0,1] and is NOT PSPI. The authorized frame regressor (inference/camera.py) and
the ARPT family (models/v01.py, models/models.py) emit PSPI on 0-16 via
`16*sigmoid`. The deprecated clip baseline (models/legacy_arpt/
experimental_image_baseline.py) historically emitted `15*sigmoid` on 0-15, which
is inconsistent. This module fixes that in a *versioned* way: new runs use the
0-16 contract; any legacy 0-15 checkpoint must be converted explicitly with
`rescale_legacy`, never reinterpreted silently.

Pure numpy, no torch, so it is safe to import anywhere (live, training, tests).
PSPI here is observed/annotated facial-action PSPI, not a pain diagnosis.
"""
import numpy as np

PSPI_MAX = 16.0
PSPI_MIN = 0.0
PSPI_SCALE_VERSION = "pspi-0to16-v1"
LEGACY_PSPI_MAX = 15.0  # deprecated clip-baseline head scale

# Prager-Solomon-Ivan-Kozak (PSPI) AU order used across the Face stack.
AU_ORDER = (4, 6, 7, 9, 10, 43)


def anatomical_prior(au):
    """F1 anatomical prior P(a)=a4+max(a6,a7)+max(a9,a10)+a43, range 0-16.

    `au` has a trailing axis of length 6 in AU_ORDER. AU4/6/7/9/10 are 0-5
    intensities; AU43 is binary (0 or 1). Returns the prior with the AU axis
    removed. Inputs are not range-checked here beyond shape; callers that need
    strict bounds use `in_contract`.
    """
    a = np.asarray(au, dtype=np.float64)
    if a.shape[-1] != 6:
        raise ValueError(f"expected trailing AU axis of 6 ({AU_ORDER}), got {a.shape}")
    a4, a6, a7, a9, a10, a43 = (a[..., i] for i in range(6))
    return a4 + np.maximum(a6, a7) + np.maximum(a9, a10) + a43


def in_contract(value):
    """True where value is finite and within [0, 16]."""
    v = np.asarray(value, dtype=np.float64)
    return bool(np.all(np.isfinite(v)) and np.all((v >= PSPI_MIN) & (v <= PSPI_MAX)))


def rescale_legacy(value, from_max=LEGACY_PSPI_MAX):
    """Explicitly convert a deprecated 0-`from_max` PSPI value to the 0-16 contract.

    This is the ONLY sanctioned way to bring a 0-15 legacy prediction onto the
    current contract. It is intentionally a named, visible call so no code path
    silently treats a 0-15 output as if it were 0-16.
    """
    if from_max <= 0:
        raise ValueError("from_max must be positive")
    return np.asarray(value, dtype=np.float64) * (PSPI_MAX / float(from_max))


if __name__ == "__main__":
    assert anatomical_prior([0, 0, 0, 0, 0, 0]) == 0.0
    assert anatomical_prior([5, 5, 5, 5, 5, 1]) == PSPI_MAX
    assert anatomical_prior([2, 3, 4, 1, 2, 1]) == 9.0
    assert rescale_legacy(15.0) == 16.0 and rescale_legacy(7.5) == 8.0
    assert in_contract(9.0) and not in_contract(16.5) and not in_contract(float("nan"))
    print("PASS pspi_contract", PSPI_SCALE_VERSION)

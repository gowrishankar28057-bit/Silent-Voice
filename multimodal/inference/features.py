"""Build real fusion inputs from aligned per-modality records.

Repairs the integrated-provider defect `self.fusion.predict({}, {}, {}, cov)`:
turns each modality's observation record into a fixed-dimension feature vector, an
availability mask (available AND fresh) and a measured quality, so the
reliability-aware fusion receives actual evidence instead of empty dictionaries.

Dimensions match the fusion checkpoints (`DEFAULT_DIMS_4` / legacy). Correlated
face/body come from one camera but are projected separately upstream and are not
double-counted here. A missing/stale/error modality contributes availability 0
(no evidence), never a fabricated vector.
"""
import numpy as np

DIMS = {"face": 8, "body": 11, "sound": 6, "spinal": 8}


def _flatten_numeric(obj, out):
    if obj is None:
        return
    if isinstance(obj, bool):
        out.append(1.0 if obj else 0.0)
    elif isinstance(obj, (int, float)):
        v = float(obj)
        out.append(v if np.isfinite(v) else 0.0)
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            _flatten_numeric(x, out)
    elif isinstance(obj, dict):
        for k in sorted(obj):
            _flatten_numeric(obj[k], out)


def record_vector(record, dim):
    """Fixed-dim numeric vector from a record's features (+ quality), pad/truncate.
    Honest: uses whatever measured values the record exposes; no invention."""
    vals = []
    if record:
        feats = record.get("features")
        if isinstance(feats, dict) and "fusion_vector" in feats:
            _flatten_numeric(feats["fusion_vector"], vals)   # explicit vector wins
        else:
            _flatten_numeric(feats, vals)
        _flatten_numeric(record.get("quality"), vals)
    vals = (vals + [0.0] * dim)[:dim]
    return np.asarray(vals, dtype=np.float32)


def fusion_inputs(aligned, dims=None):
    """aligned: {m: {"record","stale",...}}. Returns (feats, avail, qual, coverage)
    with torch-free numpy arrays; the fusion wrapper casts to tensors."""
    dims = dims or DIMS
    feats, avail, qual = {}, {}, {}
    fresh_available = 0
    for m, dim in dims.items():
        info = aligned.get(m) or {}
        rec = info.get("record")
        fresh = bool(rec) and not info.get("stale", True)
        ok = bool(rec) and rec.get("status") == "available" and fresh
        feats[m] = record_vector(rec, dim)
        avail[m] = 1.0 if ok else 0.0
        q = rec.get("quality") if rec else None
        qual[m] = float(q) if (ok and isinstance(q, (int, float))) else 0.0
        if ok:
            fresh_available += 1
    coverage = fresh_available / len(dims) if dims else 0.0
    return feats, avail, qual, coverage


if __name__ == "__main__":
    aligned = {
        "face": {"record": {"status": "available", "quality": 0.8,
                            "features": {"fusion_vector": [0.8, 0.5, 0.5, 0.3, 1.1, 0.0, 0.04, 0.1]}},
                 "stale": False},
        "body": {"record": {"status": "available", "quality": 0.7,
                            "features": {"breaths_per_min": 15, "signed_expansion_E": 0.2}},
                 "stale": False},
        "sound": {"record": {"status": "unavailable", "quality": None, "features": None},
                  "stale": True},
        "spinal": {"record": None, "stale": True},
    }
    feats, avail, qual, cov = fusion_inputs(aligned)
    assert feats["face"].shape == (8,) and feats["body"].shape == (11,)
    assert avail["face"] == 1.0 and avail["sound"] == 0.0 and avail["spinal"] == 0.0
    assert qual["face"] == 0.8 and qual["sound"] == 0.0
    assert abs(cov - 0.5) < 1e-9, cov            # 2 of 4 fresh+available
    # 3-way (legacy live) dims
    f3, a3, q3, c3 = fusion_inputs(aligned, dims={"face": 8, "body": 11, "sound": 6})
    assert set(f3) == {"face", "body", "sound"} and abs(c3 - 2 / 3) < 1e-9
    print("PASS multimodal.features  real feats/avail/qual; coverage=%.2f" % cov)

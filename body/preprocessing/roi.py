"""B1 - normalized reference geometry and abdominal ROI (pure numpy).

From MediaPipe-style pose landmarks (33 x [x, y, z, visibility], normalized image
coords) we build: torso center C (hip midpoint), torso scale s (shoulder-hip
distance), normalized landmarks P = (J - C) / s, and an abdominal ROI box between
the lower ribs (shoulder + 0.4*(hip - shoulder)) and the pelvis (hip), spanning
the hip width. The ROI is rejected when scale is unstable or the torso corners are
occluded. Monocular depth is NOT assumed metric; only image-plane motion is used.
"""
import numpy as np

L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24
MIN_VIS = 0.55
MIN_SCALE_PX = 12.0
ROI_TOP_FRAC = 0.40    # lower ribs along the shoulder->hip axis
ROI_BOT_FRAC = 1.00    # pelvis
ROI_WIDTH_FACTOR = 1.3  # fraction of hip width on each side


def _pt(lm, i, w, h):
    x, y, z, v = lm[i]
    return np.array([x * w, y * h]), float(v)


def geometry(landmarks, width, height):
    """Returns dict with center, scale, normalized torso points and visibility,
    or {'status':'unavailable', ...} when the torso is not usable."""
    lm = np.asarray(landmarks, float)
    if lm.shape[0] < 33 or lm.shape[1] < 4 or not np.isfinite(lm[[L_SH, R_SH, L_HIP, R_HIP]]).all():
        return {"status": "unavailable", "reason": "missing landmarks"}
    corners = [(_pt(lm, i, width, height)) for i in (L_SH, R_SH, L_HIP, R_HIP)]
    if any(v < MIN_VIS for _, v in corners):
        return {"status": "unavailable", "reason": "torso occluded"}
    (lsh, _), (rsh, _), (lhip, _), (rhip, _) = corners
    shoulder = (lsh + rsh) / 2.0
    hip = (lhip + rhip) / 2.0
    scale = float(np.linalg.norm(shoulder - hip))
    if scale < MIN_SCALE_PX:
        return {"status": "unavailable", "reason": "unstable scale"}
    return {"status": "available", "center": hip, "scale": scale,
            "shoulder": shoulder, "hip": hip,
            "hip_width": float(np.linalg.norm(lhip - rhip))}


def normalize_point(point, geo):
    return (np.asarray(point, float) - geo["center"]) / geo["scale"]


def abdominal_roi(landmarks, width, height):
    """Returns (box, geo) where box=(x0,y0,x1,y1) ints clipped to frame, or
    (None, geo) if unavailable."""
    geo = geometry(landmarks, width, height)
    if geo["status"] != "available":
        return None, geo
    shoulder, hip = geo["shoulder"], geo["hip"]
    axis = hip - shoulder
    top = shoulder + ROI_TOP_FRAC * axis
    bot = shoulder + ROI_BOT_FRAC * axis
    cx = (top[0] + bot[0]) / 2.0
    half_w = max(geo["hip_width"] * ROI_WIDTH_FACTOR / 2.0, geo["scale"] * 0.25)
    y0, y1 = sorted((top[1], bot[1]))
    x0, x1 = cx - half_w, cx + half_w
    box = (max(int(x0), 0), max(int(y0), 0),
           min(int(x1), width), min(int(y1), height))
    if box[2] - box[0] < 4 or box[3] - box[1] < 4:
        return None, {"status": "unavailable", "reason": "degenerate ROI"}
    # abdomen anchor (torso-normalized) for proximity, matching motion_quality 0.72.
    geo["abdomen_norm"] = normalize_point(shoulder + 0.72 * axis, geo)
    return box, geo


if __name__ == "__main__":
    lm = np.zeros((33, 4))
    lm[:, 3] = 1.0
    lm[L_SH] = [0.40, 0.30, 0, 1]
    lm[R_SH] = [0.60, 0.30, 0, 1]
    lm[L_HIP] = [0.43, 0.60, 0, 1]
    lm[R_HIP] = [0.57, 0.60, 0, 1]
    box, geo = abdominal_roi(lm, 640, 480)
    assert geo["status"] == "available" and box is not None, geo
    assert box[1] < box[3] and box[0] < box[2]
    bad = np.zeros((33, 4))  # all visibility 0
    _, g2 = abdominal_roi(bad, 640, 480)
    assert g2["status"] == "unavailable"
    print("PASS roi  box=%s  scale=%.1f" % (box, geo["scale"]))

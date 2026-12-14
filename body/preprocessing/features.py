from pathlib import Path
import urllib.request
import numpy as np
import cv2
import mediapipe as mp

MODEL = Path('models/pose_landmarker_full.task')
JOINTS = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
NAMES = [f'j{i}_{k}' for i in JOINTS for k in ('x','y','z','v')]

def make_detector():
    MODEL.parent.mkdir(exist_ok=True)
    if not MODEL.exists():
        urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task', MODEL.with_suffix('.tmp'))
        MODEL.with_suffix('.tmp').replace(MODEL)
    return mp.tasks.vision.PoseLandmarker.create_from_options(mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)), num_poses=1))

def extract(detector, frame):
    h,w = frame.shape[:2]
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    if not result.pose_landmarks:
        return None, None
    points = result.pose_landmarks[0]
    p = np.array([[x.x*w, x.y*h, x.z*w, x.visibility] for x in points], dtype=float)
    if not np.isfinite(p).all() or min(p[[11,12,23,24],3]) < .5 or np.mean(p[JOINTS,3] >= .5) < .7:
        return None, points
    center = (p[23,:3] + p[24,:3])/2
    scale = np.linalg.norm((p[11,:2]+p[12,:2])/2 - center[:2])
    if scale < 5:
        return None, points
    f = p[JOINTS].copy()
    f[:,:3] = (f[:,:3]-center)/scale
    f[f[:,3]<.5,:3] = 0
    return f.flatten(), points

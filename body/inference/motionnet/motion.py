import argparse, time, urllib.request
from pathlib import Path
from collections import deque
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'models' / 'pose_landmarker_full.task'
CHECKPOINT = ROOT / 'models' / 'motion.pt'
URL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task'
LABELS = ('still', 'repositioning', 'repeated_movement', 'guarding_like')
N, HZ = 30, 10
EDGES = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28)]

def get_model():
    MODEL.parent.mkdir(exist_ok=True)
    if not MODEL.exists():
        tmp = MODEL.with_suffix('.part')
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(MODEL)
    return MODEL

def features(raw):
    # 33 x (x,y,visibility); torso-centered, scale-normalized, low-quality points masked.
    raw = np.asarray(raw, dtype=np.float32)
    xy, v = raw[:, :2], raw[:, 2]
    center = (xy[11] + xy[12]) / 2
    scale = max(float(np.linalg.norm(xy[11] - xy[12])), .05)
    xy = (xy-center)/scale
    xy[v < .5] = 0
    return np.column_stack((xy, v)).reshape(-1).astype(np.float32)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--subject')
    p.add_argument('--label', choices=LABELS)
    p.add_argument('--predict', action='store_true')
    p.add_argument('--gemini', action='store_true', help='G sends current predicted event only, no images')
    a = p.parse_args()
    if bool(a.subject) != bool(a.label): p.error('--subject and --label must be supplied together')
    if a.subject and (not a.subject.isascii() or not a.subject.replace('-','').isalnum()): p.error('Use an anonymous alphanumeric subject ID')
    if a.gemini and not a.predict: p.error('--gemini requires --predict')
    if a.predict:
        import torch
        from network import MotionNet
        ck = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
        if tuple(ck['labels']) != LABELS: raise ValueError('Checkpoint labels mismatch')
        net = MotionNet(); net.load_state_dict(ck['state']); net.eval()
    opts = vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(get_model())), running_mode=vision.RunningMode.VIDEO, num_poses=1)
    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened(): raise RuntimeError('Cannot open camera; close other camera apps or try --camera 1')
    seq = deque(maxlen=N); last = -1; last_ms = -1; recording = False; status = 'Preview'; pred = None; saved = 0
    try:
        with vision.PoseLandmarker.create_from_options(opts) as detector:
            while True:
                ok, frame = cap.read()
                if not ok: break
                now = time.monotonic(); ms = max(last_ms+1, int(now*1000)); last_ms = ms
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
                h,w = frame.shape[:2]; quality = False
                if result.pose_landmarks:
                    lm = result.pose_landmarks[0]
                    # Correct x/y for pixel aspect ratio before feature normalization.
                    raw = np.array([[q.x*w/h,q.y,q.visibility] for q in lm],dtype=np.float32)
                    quality = min(raw[11,2], raw[12,2]) >= .5 and np.mean(raw[[11,12,13,14,15,16,23,24],2]>=.5)>=.75
                    for i,j in EDGES:
                        if min(lm[i].visibility,lm[j].visibility)>=.5:
                            cv2.line(frame,(int(lm[i].x*w),int(lm[i].y*h)),(int(lm[j].x*w),int(lm[j].y*h)),(60,220,90),2)
                    for q in lm:
                        if q.visibility>=.5: cv2.circle(frame,(int(q.x*w),int(q.y*h)),3,(255,180,0),-1)
                if not quality:
                    seq.clear(); pred = None; status = 'Insufficient visibility'; recording = False
                elif now-last>=1/HZ:
                    if last>0 and now-last>.25: seq.clear(); pred=None
                    last=now
                    if recording or a.predict:
                        seq.append(features(raw))
                    if len(seq)==N and recording:
                        folder=ROOT/'data'/a.subject/a.label; folder.mkdir(parents=True,exist_ok=True)
                        np.save(folder/f'{time.time_ns()}.npy',np.stack(seq)); saved+=1; recording=False; status=f'Saved clips: {saved}'; seq.clear()
                    elif len(seq)==N and a.predict:
                        with torch.inference_mode():
                            probs=net(torch.from_numpy(np.stack(seq))[None]).softmax(1)[0]
                        idx=int(probs.argmax()); score=float(probs[idx]); pred=(LABELS[idx],score) if score>=.75 else None
                        status=f'{pred[0]} score {score:.2f}' if pred else 'Uncertain movement pattern'
                    elif recording: status=f'Recording {len(seq)}/{N}'
                    elif a.predict: status=f'Buffer {len(seq)}/{N}'
                    elif status=='Insufficient visibility': status='Preview'
                cv2.putText(frame,status,(12,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
                cv2.putText(frame,'Demo only | R: record | G: summary | Q: quit',(12,58),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
                cv2.imshow('SilentVoice Motion Intelligence',frame)
                key=cv2.waitKey(1)&255
                if key==ord('q'): break
                if key==ord('r') and a.subject and quality and not a.predict:
                    seq.clear(); recording=True
                if key==ord('g') and a.gemini and pred and quality:
                    from gemini_summary import summarize
                    try: print(summarize(*pred))
                    except Exception as e: print('Gemini request failed:', type(e).__name__)
                    seq.clear(); pred=None; last=-1
    finally:
        cap.release(); cv2.destroyAllWindows()

if __name__=='__main__': main()

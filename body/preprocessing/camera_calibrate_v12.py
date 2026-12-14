"""Optional local camera-domain data. Separate recording sessions; no pain labels."""
import argparse, time, uuid
from pathlib import Path
import cv2, pandas as pd, numpy as np
from features import NAMES, extract, make_detector

LABELS={'1':'standing','2':'sitting','3':'lying'}
def main():
    p=argparse.ArgumentParser(); p.add_argument('--split',required=True,choices=['train','val','test']); p.add_argument('--camera',type=int,default=0); a=p.parse_args()
    root=Path('data/camera_v12'); root.mkdir(parents=True,exist_ok=True)
    session=uuid.uuid4().hex; rows=[]; counts={x:0 for x in LABELS.values()}; label=None; start=0.; last=-1e9
    cap=cv2.VideoCapture(a.camera); cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    if not cap.isOpened(): raise SystemExit('Camera unavailable')
    print('Press 1 standing, 2 sitting, 3 lying AFTER getting into that posture. S stops, Q saves/exits. Each clip lasts 15 seconds; repeat from different angles within your planned setup. Do not record transitions.')
    try:
        with make_detector() as det:
            while True:
                ok,frame=cap.read()
                if not ok: break
                if frame.shape[1]>640: frame=cv2.resize(frame,(640,round(frame.shape[0]*640/frame.shape[1])))
                f,pts=extract(det,frame); now=time.monotonic()
                if label and now-start>=15: label=None
                if label and now-start>=1 and now-last>=.33 and f is not None and np.isfinite(f).all():
                    # Require at least one complete visible lower-body chain and on-screen torso.
                    visible=lambda i: pts[i].visibility>=.55 and 0<=pts[i].x<1 and 0<=pts[i].y<1
                    if all(visible(i) for i in (11,12,23,24)) and any(all(visible(i) for i in chain) for chain in ((23,25,27),(24,26,28))):
                        rows.append(dict(zip(NAMES,f),label=label,split=a.split,session=session)); counts[label]+=1; last=now
                if pts:
                    h,w=frame.shape[:2]
                    for pt in pts:
                        if pt.visibility>=.55: cv2.circle(frame,(int(pt.x*w),int(pt.y*h)),3,(0,255,0),-1)
                cv2.putText(frame,f'{a.split} | {label or "idle"} | 1/2/3 start S stop Q save',(10,25),0,.55,(0,255,255),2)
                cv2.putText(frame,str(counts),(10,52),0,.5,(0,255,255),1)
                cv2.imshow('V12 camera calibration',frame); key=cv2.waitKey(1)&255
                if key in (ord('q'),27): break
                if key==ord('s'): label=None
                if chr(key) in LABELS: label=LABELS[chr(key)]; start=now; last=-1e9
    finally:
        cap.release(); cv2.destroyAllWindows()
        if rows:
            path=root/f'{a.split}_{session}.csv'; pd.DataFrame(rows).to_csv(path,index=False); print('Saved',path,counts)
        else: print('No valid samples collected.')
if __name__=='__main__': main()

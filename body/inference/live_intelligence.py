"""SilentVoice Motion Intelligence: display-only upgrade for ML V1.
Run from the project root. The existing feature extraction/model are unchanged.
"""
import argparse
import json
import math
import time
import threading
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from motion_core import MotionWindow, from_mp, describe, observations
from motion_events import EventTracker, write_latest, append_event

# OpenCV colors are BGR.
BG = (21, 16, 12)
PANEL = (35, 27, 20)
BORDER = (75, 61, 44)
WHITE = (240, 244, 246)
MUTED = (170, 160, 145)
CYAN = (240, 215, 65)
TEAL = (178, 232, 70)
AMBER = (50, 190, 255)
RED = (60, 75, 255)
GRAY = (120, 120, 120)
FONT = cv2.FONT_HERSHEY_SIMPLEX

CONNECTIONS = [
    (11,12), (11,23), (12,24), (23,24),
    (11,13), (13,15), (12,14), (14,16),
    (15,17), (15,19), (15,21), (17,19),
    (16,18), (16,20), (16,22), (18,20),
    (23,25), (25,27), (24,26), (26,28),
    (27,29), (29,31), (27,31), (28,30), (30,32), (28,32),
    (0,1), (1,2), (2,3), (3,7), (0,4), (4,5), (5,6), (6,8), (9,10)
]
# Region markers are projected approximations, not anatomical pain localization.
REGIONS = {
    'left_shoulder': (11,), 'right_shoulder': (12,),
    'left_elbow': (13,), 'right_elbow': (14,),
    'left_knee': (25,), 'right_knee': (26,),
    'lower_back': (23,24), 'neck': (11,12),
    'left_wrist': (15,), 'right_wrist': (16,),
    'left_hip': (23,), 'right_hip': (24,),
    'head': (0,), 'chest': (11,12,23,24),
    'unknown': (),
}
DEMO_KEYS = dict(zip('12345678', ('left_shoulder','right_shoulder','left_elbow',
    'right_elbow','left_knee','right_knee','lower_back','unknown')))


def text(img, s, x, y, size=.55, color=WHITE, thickness=1):
    cv2.putText(img, str(s), (int(x),int(y)), FONT, size, color, thickness, cv2.LINE_AA)


def box(img, x, y, w, h, fill=PANEL, border=BORDER):
    cv2.rectangle(img, (x,y), (x+w,y+h), fill, -1)
    cv2.rectangle(img, (x,y), (x+w,y+h), border, 1, cv2.LINE_AA)


def empty_signal(message='No discomfort input'):
    return {'active':False, 'source':'none', 'region':'unknown', 'note':message}


def read_signal(path, now=None, max_age=5.0):
    """Read a fresh, explicit indication from an upstream component.
    No input, stale data, malformed input, or an inactive signal is NOT no pain.
    """
    now = time.time() if now is None else now
    try:
        obj = json.loads(Path(path).read_text(encoding='utf-8'))
        stamp = float(obj['timestamp'])
        source = obj['source']
        region = obj.get('region','unknown')
        if not math.isfinite(stamp) or not -1 <= now-stamp <= max_age:
            return empty_signal('External signal stale')
        if source not in ('facial_model','sensor_mat','caregiver'):
            return empty_signal('Invalid signal source')
        if type(obj['active']) is not bool or region not in REGIONS:
            return empty_signal('Invalid signal fields')
        if not obj['active']:
            return empty_signal('No active external alert')
        if source == 'facial_model':
            region = 'unknown'  # A face signal cannot identify a body region.
        return {'active':True,'source':source,'region':region,'note':'External indication only'}
    except (OSError, ValueError, KeyError, TypeError):
        return empty_signal('External signal unavailable')


class DisplayTracker:
    """EMA smoothing only for drawing; never feeds the trained model."""
    def __init__(self, alpha=.58):
        self.alpha = alpha
        self.prev = {}

    def points(self, landmarks, w, h):
        out = {}
        if landmarks is None:
            self.prev.clear()
            return out
        for i, p in enumerate(landmarks):
            if (p.visibility >= .5 and math.isfinite(p.x) and math.isfinite(p.y)
                and 0 <= p.x < 1 and 0 <= p.y < 1):
                cur = np.array([p.x*w,p.y*h], dtype=float)
                if i in self.prev and np.linalg.norm(cur-self.prev[i]) < .18*max(w,h):
                    cur = self.alpha*cur + (1-self.alpha)*self.prev[i]
                out[i] = cur
        self.prev = out
        return {i:tuple(np.rint(p).astype(int)) for i,p in out.items()}


def region_point(points, region):
    ids = REGIONS.get(region, ())
    if not ids or any(i not in points for i in ids):
        return None
    if region=='chest':
        sh=np.mean([points[11],points[12]],axis=0); hip=np.mean([points[23],points[24]],axis=0)
        return tuple(np.rint(sh+.33*(hip-sh)).astype(int))
    return tuple(np.rint(np.mean([points[i] for i in ids],axis=0)).astype(int))


def skeleton(view, points, signal, clock):
    """Glowing anti-aliased bones and rings; red is an alert overlay, not an ML result."""
    if not points:
        return view
    h,w = view.shape[:2]
    scale = max(.65,min(w,h)/540)
    def thick(n): return max(1,round(n*scale))
    # Draw the glow on a small separate layer and add it to the video.
    glow = np.zeros_like(view)
    for a,b in CONNECTIONS:
        if a in points and b in points:
            cv2.line(glow,points[a],points[b],(125,105,20),thick(10),cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow,(0,0),max(2,3*scale))
    view = cv2.addWeighted(view,.90,glow,.85,0)
    for a,b in CONNECTIONS:
        if a in points and b in points:
            cv2.line(view,points[a],points[b],(22,33,40),thick(6),cv2.LINE_AA)
            cv2.line(view,points[a],points[b],CYAN,thick(3),cv2.LINE_AA)
    # Stylized central torso guide (not a measured spine).
    if all(i in points for i in (11,12,23,24)):
        a=region_point(points,'neck'); b=region_point(points,'lower_back')
        for t in np.linspace(0,.9,9):
            p=tuple(np.rint((1-t)*np.array(a)+t*np.array(b)).astype(int))
            q=tuple(np.rint((1-t-.045)*np.array(a)+(t+.045)*np.array(b)).astype(int))
            cv2.line(view,p,q,TEAL,thick(2),cv2.LINE_AA)
    for i,p in points.items():
        radius = thick(5 if i >= 11 else 2)
        cv2.circle(view,p,radius+thick(2),(20,32,40),-1,cv2.LINE_AA)
        cv2.circle(view,p,radius,TEAL,thick(2),cv2.LINE_AA)
        cv2.circle(view,p,max(1,radius//3),WHITE,-1,cv2.LINE_AA)
    if signal['active']:
        center=region_point(points,signal['region'])
        alert_color=AMBER if signal['source']=='proximity_rule' else RED
        if center is not None:
            r=thick(29)
            layer=view.copy()
            cv2.circle(layer,center,r,alert_color,-1,cv2.LINE_AA)
            view=cv2.addWeighted(view,.77,layer,.23,0)
            cv2.circle(view,center,r,alert_color,thick(2),cv2.LINE_AA)
            pulse=r+thick(7+5*(1+math.sin(clock*5)))
            cv2.circle(view,center,pulse,alert_color,thick(2),cv2.LINE_AA)
            cv2.circle(view,center,thick(7),alert_color,-1,cv2.LINE_AA)
            cv2.circle(view,center,thick(3),WHITE,-1,cv2.LINE_AA)
    return view


def dashboard(frame, pts, tracker, label, score, elapsed, fps, signal, demo=False, gemini=False, clock=None, valid_features=False, motion=None):
    clock = time.monotonic() if clock is None else clock
    canvas=np.full((720,1280,3),BG,dtype=np.uint8)
    text(canvas,'SILENTVOICE',24,40,.91,WHITE,2)
    text(canvas,'/  MOTION INTELLIGENCE',249,40,.63,CYAN,1)
    text(canvas,'RESEARCH PROTOTYPE',1035,36,.47,MUTED)
    cv2.line(canvas,(24,58),(1256,58),BORDER,1,cv2.LINE_AA)
    x,y,ww,hh=24,80,850,574
    box(canvas,x,y,ww,hh,fill=(12,12,12))
    fh,fw=frame.shape[:2]
    ratio=min((ww-2)/fw,(hh-2)/fh)
    vw,vh=max(1,int(fw*ratio)),max(1,int(fh*ratio))
    view=cv2.resize(frame,(vw,vh),interpolation=cv2.INTER_AREA if ratio<1 else cv2.INTER_LINEAR)
    points=tracker.points(pts,vw,vh)
    view=skeleton(view,points,signal,clock)
    ox=x+(ww-vw)//2; oy=y+(hh-vh)//2
    canvas[oy:oy+vh,ox:ox+vw]=view
    # Top camera badge.
    box(canvas,x+12,y+12,158,30,fill=(24,26,26))
    cv2.circle(canvas,(x+25,y+27),4,TEAL if points else AMBER,-1,cv2.LINE_AA)
    text(canvas,'LIVE CAMERA',x+37,y+33,.45)
    if signal['active']:
        box(canvas,x+184,y+12,ww-196,30,fill=(27,27,80),border=AMBER if signal['source']=='proximity_rule' else RED)
        banner='HAND PROXIMITY - RULE (PAIN UNKNOWN)' if signal['source']=='proximity_rule' else 'SIMULATED ALERT' if signal['source']=='demo' else 'BODY GESTURE - REVIEW (PAIN UNKNOWN)' if signal['source']=='body_action_ml' else 'POSSIBLE DISCOMFORT - REVIEW'
        text(canvas,banner,x+198,y+33,.53,WHITE,1)
    elif not points:
        text(canvas,'BODY NOT VISIBLE',x+22,y+hh-22,.65,AMBER,2)
    px,pw=894,362
    box(canvas,px,80,pw,185)
    text(canvas,'01  POSTURE MODEL',px+16,108,.5,MUTED)
    text(canvas,label.replace('_',' ').upper(),px+16,151,.97,WHITE,2)
    shown_score = score if label!='unknown' else 0
    text(canvas,('RF score: %.0f%%'%(100*shown_score)) if label!='unknown' else 'RF score: unavailable',px+16,183,.52,CYAN)
    cv2.rectangle(canvas,(px+16,195),(px+pw-16,203),BORDER,-1)
    if shown_score>0:
        cv2.rectangle(canvas,(px+16,195),(px+16+int((pw-32)*min(1,shown_score)),203),CYAN,-1)
    text(canvas,f'Posture duration: {elapsed:.1f} s',px+16,238,.53,WHITE)
    box(canvas,px,277,pw,104)
    text(canvas,'02  LANDMARK TRACKING',px+16,303,.5,MUTED)
    text(canvas,f'{len(points):02d} / 33 visible   |   {fps:.1f} FPS',px+16,333,.57,TEAL if points else AMBER)
    text(canvas,'ML input ready' if valid_features else 'ML input unavailable',px+16,358,.48,WHITE if valid_features else AMBER)
    box(canvas,px,393,pw,261,border=(AMBER if signal['source']=='proximity_rule' else RED) if signal['active'] else BORDER)
    text(canvas,'03  DISCOMFORT INDICATION',px+16,421,.48,MUTED)
    if signal['active']:
        text(canvas,'SIMULATED' if signal['source']=='demo' else 'REVIEW NEEDED',px+16,458,.80,AMBER if signal['source']=='proximity_rule' else RED,2)
        region=signal['region'].replace('_',' ').title()
        text(canvas,f'Region: {region}',px+16,490,.56,WHITE)
        text(canvas,'Source: '+signal['source'].replace('_',' '),px+16,517,.51,MUTED)
        marker = region_point(points,signal['region'])
        text(canvas,'Approximate region marker' if marker is not None else 'Region not visible / not known',px+16,545,.45,AMBER)
        text(canvas,'Pain and cause: unconfirmed',px+16,575,.51,WHITE)
        text(canvas,'Caregiver assessment required',px+16,607,.48,WHITE)
    else:
        text(canvas,'UNKNOWN',px+16,458,.85,AMBER,2)
        text(canvas,signal['note'],px+16,491,.48,MUTED)
        text(canvas,'No alert does not mean no pain.',px+16,525,.48,WHITE)
        text(canvas,'Pain and cause: undetermined',px+16,553,.48,WHITE)
    if motion:
        text(canvas, motion.get('display','Motion: warming up'),px+16,632,.43,CYAN)
        text(canvas, motion.get('novelty_display','Novelty: unavailable'),px+16,648,.40,MUTED)
    footer='Q  Exit   |   G  Gemini report' if gemini else 'Q  Exit'
    if demo: footer+='   |   1-2 Shoulders  3-4 Elbows  5-6 Knees  7 Lower back  8 Unknown  0 Clear'
    text(canvas,footer,24,686,.49,MUTED)
    return canvas


def main():
    from features import extract,make_detector
    p=argparse.ArgumentParser()
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--gemini',action='store_true',help='Enable manual reports with G')
    p.add_argument('--auto-gemini',action='store_true',help='Also send a report on a new body review event; consenting demos only')
    p.add_argument('--cooldown',type=float,default=60,help='Minimum seconds between Gemini calls (at least 30)')
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--demo',action='store_true',help='Simulated discomfort overlay using number keys')
    modes.add_argument('--signal-file',type=Path,help='Optional upstream JSON signal, refreshed within 5 seconds')
    a=p.parse_args()
    if a.auto_gemini and not a.gemini: p.error("--auto-gemini requires --gemini")
    a.cooldown=max(30,a.cooldown)
    if a.demo or a.signal_file: p.error("V4 is standalone body mode; use live_motion.py for demo/external signal")
    obj=joblib.load('models/posture.joblib')
    model=obj['model']
    novelty=joblib.load('models/novelty.joblib') if Path('models/novelty.joblib').exists() else None
    behavior=joblib.load('models/behavior.joblib')['model'] if Path('models/behavior.joblib').exists() else None
    motion_window=MotionWindow(); motion={}; last_motion=-1e9; votes=deque(maxlen=3)
    body_signal=empty_signal('No body review flag')
    events=EventTracker(); event=None; last_export=-1e9
    print("Models loaded: posture; novelty="+str(novelty is not None)+"; behavior="+str(behavior is not None))
    cap=cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        cap.release(); raise SystemExit('Cannot open camera')
    recent=deque(maxlen=5); last='unknown'; since=time.monotonic(); last_request=-1e9
    tracker=DisplayTracker(); demo_signal=empty_signal('Press 1-8 to simulate')
    fps=0.; prev=time.monotonic(); worker=None
    signal=empty_signal(); last_poll=-1e9
    def send_report(evidence):
        try:
            from gemini_report import report
            result=report(evidence)
            write_latest("output/gemini_report.json", {"event_id":evidence.get("event_id"),"report":result,"timestamp":time.time()})
            print(json.dumps(result,indent=2))
        except Exception as e: print('Gemini request failed:',e)
    try:
        cv2.namedWindow('SilentVoice | Motion Intelligence',cv2.WINDOW_NORMAL)
        cv2.resizeWindow('SilentVoice | Motion Intelligence',1280,720)
        with make_detector() as det:
            while True:
                ok,frame=cap.read()
                if not ok: break
                f,pts=extract(det,frame); label='unknown'; score=0.
                # Original V1 model, features, threshold and five-frame vote.
                if f is not None:
                    probs=model.predict_proba(pd.DataFrame([f],columns=obj['columns']))[0]
                    idx=int(np.argmax(probs)); score=float(probs[idx])
                    recent.append(str(model.classes_[idx]) if score>=.7 else 'unknown')
                    if len(recent)==5 and len(set(recent))==1: label=recent[-1]
                else: recent.clear()
                now=time.monotonic()
                if label!=last: last=label; since=now
                elapsed=round(now-since,1) if label!='unknown' else 0
                instant=1/max(now-prev,.001); prev=now
                fps=instant if fps==0 else .9*fps+.1*instant
                seq=motion_window.update(from_mp(pts,frame.shape[1],frame.shape[0]),now)
                new_event=False
                if seq is None:
                    event,_=events.update(now,{},label,elapsed,{},False)
                    motion={'display':'Motion: waiting for visible body','novelty_display':'Novelty: unavailable'}
                    votes.clear(); body_signal=empty_signal('Insufficient motion tracking')
                elif now-last_motion>=.5:
                    last_motion=now
                    motion=observations(seq)
                    motion['display']='Motion: '+('near '+motion['near_region'].replace('_',' ') if motion['near_region']!='unknown' else 'tracking')
                    motion['novelty_display']='Novelty: unavailable'
                    if novelty and f is not None and label in novelty['models']:
                        m=novelty['models'][label]
                        v=m.predict(pd.DataFrame([f],columns=novelty['columns']))[0]
                        motion['pose_novelty']=bool(v==-1)
                        motion['novelty_display']='Novelty: '+('unusual pose' if v==-1 else 'within baseline')
                    body_signal=empty_signal('Pain cannot be inferred from pose')
                    if behavior is not None:
                        probs=behavior.predict_proba([describe(seq)])[0]; k=int(np.argmax(probs))
                        action=str(behavior.classes_[k]); confidence=float(probs[k]); votes.append(action if confidence>=.75 else 'unknown')
                        motion.update({'action':action,'action_model_score':round(confidence,3)})
                        motion['display']='Action: '+action.replace('_',' ')+' %.0f%%'%(confidence*100)
                        targets={'touch_head':'head','touch_neck':'neck','touch_chest':'chest','touch_back':'unknown'}
                        # The back is not reliably localized from 2D landmarks; leave its region unknown.
                        if (len(votes)==3 and len(set(votes))==1 and votes[-1] in targets
                            and (action=='touch_back' or motion['near_region']==targets[action])):
                            body_signal={'active':True,'source':'body_action_ml','region':targets[votes[-1]],'note':'Performed gesture match; pain unknown'}
                    else:
                        votes.clear()
                        if motion['near_region']!='unknown':
                            body_signal=empty_signal('Hand near '+motion['near_region']+' (2D)')
                    event,new_event=events.update(now,motion,label,elapsed,body_signal,True)
                if event is not None:
                    body_signal={'active':True,'source':event['source'],'region':event['region'],'note':'Observed behavior; pain unknown'}
                elif body_signal.get('active'):
                    body_signal=empty_signal('Confirming repeated gesture')
                if a.demo: signal=demo_signal
                elif a.signal_file and now-last_poll>=.2:
                    signal=read_signal(a.signal_file); last_poll=now
                elif not a.signal_file: signal=body_signal
                ui=dashboard(frame,pts,tracker,label,score,elapsed,fps,signal,a.demo,a.gemini,now,f is not None,motion)
                cv2.imshow('SilentVoice | Motion Intelligence',ui)
                key=cv2.waitKey(1)&255
                if key in (ord('q'),27): break
                if a.demo and chr(key) in DEMO_KEYS:
                    demo_signal={'active':True,'source':'demo','region':DEMO_KEYS[chr(key)],'note':'Simulated only'}
                elif a.demo and key==ord('0'): demo_signal=empty_signal('Press 1-8 to simulate')
                evidence={'timestamp':time.time(),'event_id':event['event_id'] if event else None,
                    'posture':label,'posture_model_score':round(score,3) if label!='unknown' else None,
                    'observed_seconds':elapsed,'source':'body_motion_research_demo',
                    'tracking_available':seq is not None,
                    'behavior_model_loaded':behavior is not None,'novelty_model_loaded':novelty is not None,
                    'body_motion':{k:v for k,v in motion.items() if not k.endswith('display')},
                    'temporal_summary':events.summary(),'event':dict(event) if event else None,
                    'pain_status':'undetermined','medical_cause':'undetermined'}
                if now-last_export>=1 or new_event:
                    try: write_latest('output/body_latest.json',evidence)
                    except OSError as e: print('Local output error:',e)
                    last_export=now
                if new_event:
                    try: append_event('output/body_events.jsonl',evidence)
                    except OSError as e: print('Event log error:',e)
                    print('New observation:',event['source'],event['region'],'Pain unconfirmed')
                if (key==ord('g') or (new_event and a.auto_gemini)) and a.gemini:
                    if now-last_request>=a.cooldown and not(worker and worker.is_alive()):
                        last_request=now
                        worker=threading.Thread(target=send_report,args=(evidence,),daemon=True); worker.start()
                    else: print('Gemini skipped: cooldown or request in progress')
    finally:
        cap.release(); cv2.destroyAllWindows()

if __name__=='__main__': main()
